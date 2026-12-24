"""VisionVerify AI N-Katmanlı arka ucu için Beyaz Kutu (White-Box) birim ve entegrasyon testleri."""

import io

from fastapi import Response
from PIL import Image, PngImagePlugin
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api.routes.analyses import get_analysis_detail, list_analyses
from backend.api.routes.auth import login, register, update_profile
from backend.api.routes.health import get_health
from backend.core.config import Settings
from backend.core.exceptions import NotFoundError, UnsupportedImageError
from backend.core.model_manager import AIModelManager
from backend.core.security import decode_access_token
from backend.db.database import Base, _enable_sqlite_foreign_keys, reset_engine_for_testing
from backend.repositories.analysis_repository import AnalysisRepository
from backend.repositories.user_repository import UserRepository
from backend.schemas.api_schemas import LoginRequest, RegisterRequest, UpdateProfileRequest
from backend.services.ai_and_people_service import (
    AIForgeryAndPeopleService,
    _build_hf_inspection_views,
    _fuse_ensemble_decision,
    _fuse_hf_view_scores,
    _is_plausible_face_patch,
    _merge_multiscale_yunet_faces,
    compute_age_range,
)
from backend.services.analysis_orchestrator import AnalysisOrchestrator
from backend.services.auth_service import AuthService
from backend.services.classic_forgery_service import ClassicForgeryService
from backend.services.image_loader_service import ImageLoaderService
from backend.services.metadata_service import MetadataScannerService


def _make_png_bytes(width: int = 240, height: int = 180, ai_param: str | None = None) -> bytes:
    """İsteğe bağlı Stable Diffusion tEXt bloğu içeren bellek içi sentetik PNG oluşturur."""
    img = Image.new("RGB", (width, height), color=(35, 65, 95))
    buf = io.BytesIO()
    if ai_param:
        png_info = PngImagePlugin.PngInfo()
        png_info.add_text("parameters", ai_param)
        img.save(buf, format="PNG", pnginfo=png_info)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def test_singleton_model_manager_loads_once() -> None:
    """Beyaz Kutu: AIModelManager Singleton kimliğini ve modelin yalnızca bir kez yüklendiğini doğrular."""
    AIModelManager.reset_for_testing()
    settings = Settings(device_mode="cpu", use_fp16=True)
    m1 = AIModelManager.get_instance(settings)
    m2 = AIModelManager.get_instance(settings)

    assert m1 is m2
    assert m1.device == "cpu"
    assert m1.fp16_enabled is False

    calls = {"n": 0}

    def loader() -> dict[str, int]:
        calls["n"] += 1
        return {"ok": 1}

    assert m1.get_or_load("unit_model", loader) is m2.get_or_load("unit_model", loader)
    assert calls["n"] == 1
    AIModelManager.reset_for_testing()


def test_image_loader_magic_bytes_validation() -> None:
    """Beyaz Kutu: geçerli PNG'nin geçtiğini ve görsel olmayan verinin UnsupportedImageError fırlattığını doğrular."""
    loader = ImageLoaderService(Settings(max_upload_mb=5))
    loaded = loader.load("sample.png", _make_png_bytes())
    assert loaded.file_format == "PNG"
    assert loaded.width == 240
    assert loaded.height == 180
    assert len(loaded.sha256_hash) == 64

    with pytest.raises(UnsupportedImageError):
        loader.load("fake.jpg", b"this is not an image file")


def test_classic_forgery_orb_akaze_service() -> None:
    """Beyaz Kutu: OpenCV ORB/AKAZE analizinin çözümlenmiş görsel üzerinde temiz çalıştığını doğrular."""
    loader = ImageLoaderService()
    loaded = loader.load("clean.png", _make_png_bytes(320, 240))
    result = ClassicForgeryService().analyze(loaded)
    assert result.is_forged is False
    assert 0.0 <= result.copy_move_pct <= 100.0
    assert result.orb_keypoints >= 0
    assert result.akaze_keypoints >= 0


def test_dual_ai_consensus_protects_real_phone_photos_and_catches_whatsapp_ai() -> None:
    """Beyaz Kutu: RAIW ONNX + Swin mutabakatının gerçek ve yapay zeka fotoğraflarında 7/7 ayrım sağladığını doğrular."""
    import numpy as np

    # 1. Portre (1200x1599) full + upper_center + native_detail alır; 19MP kalabalık sahne %1'lik küçük yamadan kaçınır
    pil_portrait = Image.new("RGB", (1200, 1599), color=(115, 110, 105))
    views_portrait = _build_hf_inspection_views(pil_portrait, np.asarray(pil_portrait), face_cascade=None)
    assert [name for name, _ in views_portrait] == ["full", "upper_center", "native_detail"]

    pil_crowd = Image.new("RGB", (2400, 3200), color=(115, 110, 105))
    views_crowd = _build_hf_inspection_views(pil_crowd, np.asarray(pil_crowd), face_cascade=None)
    assert [name for name, _ in views_crowd] == ["full", "upper_center"]

    # 2. Çoklu görünüm birleştirmesi temiz gerçek fotoğrafları şişirmeden sıkıştırılmış AI kırpmalarını güçlendirir
    assert _fuse_hf_view_scores({"full": 25.5, "face_portrait": 72.0, "native_detail": 64.0}) >= 65.0
    assert _fuse_hf_view_scores({"full": 0.1, "upper_center": 4.0, "native_detail": 2.0}) < 5.0

    # 3. GERÇEK telefon HDR grup fotoğrafı (deneme2.jpeg): RAIW=False (%35.4), Swin=%98.6, SRM=%54.3, Doku=%4 -> DOĞRULANDI
    g_ens, g_ai, _, g_damped, _ = _fuse_ensemble_decision(
        primary_pct=35.4,
        secondary_pct=98.6,
        spatial_pct=35.0,
        srm_noise_pct=54.3,
        texture_inconsistency_pct=4.0,
        chromatic_noise_pct=88.8,
        primary_is_raiw=True,
        raiw_detected=False,
        secondary_is_hf=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert g_damped is True
    assert g_ai is False
    assert g_ens <= 32.0

    # 3b. Pürüzlü taş duvar önünde yapay zeka tam boy fotoğrafı (deneme10.jpeg): RAIW=%47.9 + Swin=%99.8 -> YAPAY ZEKA!
    d10_ens, d10_ai, _, _, _ = _fuse_ensemble_decision(
        primary_pct=47.9,
        secondary_pct=99.8,
        spatial_pct=35.0,
        srm_noise_pct=5.0,
        texture_inconsistency_pct=4.0,
        chromatic_noise_pct=80.0,
        primary_is_raiw=True,
        raiw_detected=False,
        secondary_is_hf=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert d10_ai is True
    assert d10_ens >= 68.0

    # 4. GERÇEK çift özçekimi (deneme3.jpeg): RAIW=False (%10.6), Swin=%12.5 -> DOĞRULANDI
    c_ens, c_ai, _, _, _ = _fuse_ensemble_decision(
        primary_pct=10.6,
        secondary_pct=12.5,
        spatial_pct=35.0,
        srm_noise_pct=22.1,
        texture_inconsistency_pct=52.7,
        chromatic_noise_pct=79.3,
        primary_is_raiw=True,
        raiw_detected=False,
        secondary_is_hf=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert c_ai is False
    assert c_ens < 20.0

    # 5. Yapay zeka WhatsApp portresi (deneme.jpeg): RAIW=True (%70.1, meta:imagine) + Swin=%86.9 -> YAPAY ZEKA
    wa_ens, wa_ai, _, _, wa_verdict = _fuse_ensemble_decision(
        primary_pct=70.1,
        secondary_pct=86.9,
        spatial_pct=58.7,
        srm_noise_pct=46.0,
        texture_inconsistency_pct=62.8,
        chromatic_noise_pct=92.0,
        primary_is_raiw=True,
        raiw_detected=True,
        raiw_provider="meta",
        raiw_subfamily="meta:imagine",
        secondary_is_hf=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert wa_ai is True
    assert wa_ens >= 75.0
    assert "meta:imagine" in wa_verdict

    # 6. Yapay zeka portresi (gorsel2.jpeg): RAIW=%35.7 + Swin=%100 + SRM=%60.9 + Doku=%54.2 -> YAPAY ZEKA
    p_ens, p_ai, _, _, _ = _fuse_ensemble_decision(
        primary_pct=35.7,
        secondary_pct=100.0,
        spatial_pct=60.1,
        srm_noise_pct=60.9,
        texture_inconsistency_pct=54.2,
        chromatic_noise_pct=60.0,
        primary_is_raiw=True,
        raiw_detected=False,
        secondary_is_hf=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert p_ai is True
    assert p_ens >= 65.0

    # 7. GERÇEK web kamerası fotoğrafı (WIN_20261220...): RAIW=False (%2.9), Swin=%0.1, EXIF=True -> DOĞRULANDI
    r_ens, r_ai, _, _, _ = _fuse_ensemble_decision(
        primary_pct=2.9,
        secondary_pct=0.1,
        spatial_pct=62.6,
        srm_noise_pct=61.2,
        texture_inconsistency_pct=69.9,
        chromatic_noise_pct=31.5,
        primary_is_raiw=True,
        raiw_detected=False,
        secondary_is_hf=True,
        has_ai_tags=False,
        has_exif=True,
        threshold=45.0,
    )
    assert r_ai is False
    assert r_ens < 10.0


def test_metadata_scanner_detects_png_ai_tag_chunk() -> None:
    """Beyaz Kutu: MetadataScannerService'in PNG tEXt ve GIF Comment AI etiketlerini yakaladığını doğrular."""
    loader = ImageLoaderService()
    png_bytes = _make_png_bytes(ai_param="Steps: 30, Sampler: Euler a, Stable Diffusion XL")
    loaded = loader.load("sd_output.png", png_bytes)

    result = MetadataScannerService().scan(loaded)
    assert result.has_ai_tags is True
    assert any(t.source_container == "PNG_CHUNK" for t in result.tags)
    assert "Stable Diffusion" in result.ai_tag_summary

    # GIF89a Comment Extension (0x21 0xFE) içindeki AI üretici etiketini yakalama testi
    gif_img = Image.new("RGB", (120, 120), color=(45, 75, 105))
    gif_buf = io.BytesIO()
    gif_img.save(gif_buf, format="GIF", comment=b"Generated with Midjourney v6")
    loaded_gif = loader.load("ai_clip.gif", gif_buf.getvalue())
    gif_meta = MetadataScannerService().scan(loaded_gif)
    assert gif_meta.has_ai_tags is True
    assert any(t.source_container == "GIF_COMMENT" for t in gif_meta.tags)
    assert "Midjourney" in gif_meta.ai_tag_summary


def test_reflection_phantom_multiscale_and_duplicate_body_guards() -> None:
    """Beyaz Kutu: cam yansımalarını, yalnızca 960px hayaletlerini, düşük güvenli eşleşmemişleri ve yinelenen YOLO kutularını engeller."""
    import numpy as np

    valid_lm = [(130.0, 130.0), (170.0, 132.0), (150.0, 155.0), (136.0, 178.0), (164.0, 179.0)]

    # 1. Çok ölçekli birleştirme, doğal 1440px'de kaybolan yalnızca 960px hayaletini (<0.82) eler
    real_960 = (237, 360, 303, 447, 0.92, valid_lm)
    mirage_960 = (309, 237, 349, 286, 0.74, valid_lm)
    real_1440 = (235, 358, 304, 446, 0.93, valid_lm)
    merged = _merge_multiscale_yunet_faces([real_960, mirage_960], [real_1440])
    assert all(f[0] != 309 for f in merged)
    assert len(merged) == 2  # gerçek yüzün her iki ölçeği de tekilleştirme için korunur

    # Tek ölçekli küçük görsellerde (faces_1440 None) 960px geçişi dokunulmadan korunur
    assert len(_merge_multiscale_yunet_faces([real_960, mirage_960], None)) == 2

    # 2. 0.84 altındaki karanlık/düşük kontrastlı cam yansıması yaması reddedilir; gerçek gece ve aydınlık yüzler korunur
    scene = np.full((600, 800, 3), 145, dtype=np.uint8)
    rng = np.random.default_rng(7)
    # Karanlık düz kafe camı yansıma yaması (ortalama ~52, std ~14)
    scene[200:260, 300:350] = rng.integers(32, 72, size=(60, 50, 3), dtype=np.uint8)
    # İyi aydınlatılmış gerçek yüz yaması (ortalama ~140, std ~48)
    scene[300:380, 200:270] = rng.integers(60, 220, size=(80, 70, 3), dtype=np.uint8)
    # Yüksek YuNet güvenine (>=0.85) sahip karanlık gece yüz yaması
    scene[100:180, 500:570] = rng.integers(35, 110, size=(80, 70, 3), dtype=np.uint8)

    assert _is_plausible_face_patch(scene, (300, 200, 350, 260), score=0.73, ref_luma=145.0) is False
    assert _is_plausible_face_patch(scene, (200, 300, 270, 380), score=0.72, ref_luma=145.0) is True
    assert _is_plausible_face_patch(scene, (500, 100, 570, 180), score=0.86, ref_luma=75.0) is True

    # 3. YOLO etkinken eşleşmemiş düşük güvenli (<0.78) hayalet elenir; yüksek güvenli kalabalık yüzü korunur;
    #    zaten eşleşmiş bir yüzü kapsayan çakışan yinelenen YOLO gövde kutusu atlanır.
    svc = AIForgeryAndPeopleService(Settings(lightweight_mode=True))
    yolo_boxes = [
        (160, 250, 320, 580, 0.90),  # Gerçek yüz #1 ile eşleşen birincil gövde kutusu
        (120, 260, 300, 570, 0.82),  # Yüz #1'i kapsayan çakışan yinelenen ceket kutusu (IoU < 0.55)
    ]
    yunet_faces = [
        (200, 300, 270, 380, 0.93, valid_lm),  # Gerçek yüz #1 (YOLO kutusu 0 ile eşleşir)
        (300, 200, 350, 260, 0.73, valid_lm),  # Eşleşmemiş düşük güvenli cam yansıması -> ELE
        (500, 300, 565, 380, 0.92, valid_lm),  # Eşleşmemiş yüksek güvenli kalabalık üyesi -> KORU
    ]
    cands = svc._collect_foreground_candidates(scene, yolo_boxes, yunet_faces)
    assert len(cands) == 2
    assert all(c["face_found"] for c in cands)
    assert [c["bbox_px"][0] for c in cands] == [200, 500]


def test_dynamic_age_range_brackets() -> None:
    """Beyaz Kutu: dinamik MAE yaş aralığı dilimlerini doğrular (0-12: +-2, 13-45: +-3, 46+: +-5)."""
    assert compute_age_range(None) == (None, None, None)
    assert compute_age_range(2.0) == (1, 4, "1 - 4 Yaş")
    assert compute_age_range(8.1) == (6, 10, "6 - 10 Yaş")
    assert compute_age_range(12.0) == (10, 14, "10 - 14 Yaş")
    assert compute_age_range(13.0) == (10, 16, "10 - 16 Yaş")
    assert compute_age_range(22.4) == (19, 25, "19 - 25 Yaş")
    assert compute_age_range(45.0) == (42, 48, "42 - 48 Yaş")
    assert compute_age_range(46.0) == (41, 51, "41 - 51 Yaş")
    assert compute_age_range(57.2) == (52, 62, "52 - 62 Yaş")


def test_full_ntier_auth_settings_and_analysis_persistence() -> None:
    """Beyaz Kutu entegrasyon: sağlık -> kayıt -> giriş -> ayarlar -> analiz -> geçmiş -> detay."""
    AIModelManager.reset_for_testing()
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    import backend.db.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    reset_engine_for_testing(engine)
    session_local = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    try:
        with session_local() as session:
            # 1. Sağlık uç noktası
            health = get_health(session=session)
            assert health.status == "ok"
            assert health.database_connected is True

            # 2. Kimlik doğrulama: kayıt ve giriş
            auth_service = AuthService(UserRepository(session))
            reg = register(
                RegisterRequest(
                    full_name="Emir Can Tahtalıoğlu",
                    email="242804011@ogr.cbu.edu.tr",
                    password="Vision2026!",
                ),
                service=auth_service,
            )
            claims = decode_access_token(reg.access_token)
            assert claims["email"] == "242804011@ogr.cbu.edu.tr"

            logged_in = login(
                LoginRequest(email="242804011@ogr.cbu.edu.tr", password="Vision2026!"),
                service=auth_service,
            )
            assert logged_in.user.id == reg.user.id

            # 3. Ayar güncellemesi
            user_entity = auth_service.get_user(reg.user.id)
            updated = update_profile(
                UpdateProfileRequest(
                    full_name="Emir Can T.",
                    email="242804011@ogr.cbu.edu.tr",
                    auto_pdf_report=True,
                    save_history=True,
                    email_notifications=False,
                    default_analysis_mode="forensic",
                ),
                current_user=user_entity,
                service=auth_service,
            )
            assert updated.full_name == "Emir Can T."
            assert updated.preferences.default_analysis_mode == "forensic"

            # 4. 6 aşamalı tam analizi çalıştır ve 4 normalize tabloya kaydet
            orchestrator = AnalysisOrchestrator(
                AnalysisRepository(session),
                settings=Settings(lightweight_mode=True),
            )
            created = orchestrator.run_and_persist(
                filename="kampus_test.png",
                raw_bytes=_make_png_bytes(320, 240),
                user_id=user_entity.id,
                analysis_mode="forensic",
            )
            assert created.filename == "kampus_test.png"
            assert created.format == "PNG"
            assert not created.imageUrl.startswith("data:image/")
            assert created.imageUrl.startswith(("storage://", "https://"))

            # 5. KPI, sayfalama ve sıkı kullanıcı izolasyonu ile geçmiş uç noktası
            hist_resp = Response()
            history = list_analyses(
                response=hist_resp,
                q="kampus",
                date="all",
                status="all",
                people="all",
                page=1,
                page_size=5,
                current_user=user_entity,
                orchestrator=orchestrator,
            )
            assert hist_resp.headers["Cache-Control"] == "no-store, private"
            assert history.kpi.total == 1
            assert history.items[0].id == created.id

            # 6. report_code ile detay uç noktası (sahip kullanıcı başarılı olur)
            detail_resp = Response()
            detail = get_analysis_detail(
                report_code=created.id,
                response=detail_resp,
                current_user=user_entity,
                orchestrator=orchestrator,
            )
            assert detail.id == created.id
            assert detail.filename == "kampus_test.png"

            # 7. İkinci kullanıcı ilk kullanıcının geçmişini veya rapor detayını göremez (IDOR engellendi)
            reg_b = register(
                RegisterRequest(
                    full_name="Test User B",
                    email="userb@example.com",
                    password="Vision2026!",
                ),
                service=auth_service,
            )
            user_b = auth_service.get_user(reg_b.user.id)
            created_b = orchestrator.run_and_persist(
                filename="userb_only.png",
                raw_bytes=_make_png_bytes(320, 240),
                user_id=user_b.id,
                analysis_mode="standard",
            )
            # Ayrıca sahipsiz (user_id=None) bir kayıt ekle ve hiçbir kullanıcının bunu görmediğini doğrula
            orchestrator.run_and_persist(
                filename="orphan.png",
                raw_bytes=_make_png_bytes(320, 240),
                user_id=None,
                analysis_mode="standard",
            )

            hist_b = list_analyses(
                response=Response(),
                q="",
                date="all",
                status="all",
                people="all",
                page=1,
                page_size=10,
                current_user=user_b,
                orchestrator=orchestrator,
            )
            assert hist_b.kpi.total == 1
            assert [item.id for item in hist_b.items] == [created_b.id]

            with pytest.raises(NotFoundError):
                get_analysis_detail(
                    report_code=created.id,
                    response=Response(),
                    current_user=user_b,
                    orchestrator=orchestrator,
                )
    finally:
        reset_engine_for_testing(None)
        AIModelManager.reset_for_testing()
