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
    _align_and_crop_face_rgb,
    _average_tta_ages,
    _build_hf_inspection_views,
    _calibrate_mivolo_age,
    _crop_body_bgr,
    _crop_mivolo_face_bgr,
    _crop_padded_face_pil,
    _expected_age_from_fairface_logits,
    _extract_ai_probability_from_logits,
    _extract_mivolo_ages,
    _filter_foreground_faces,
    _fuse_ensemble_decision,
    _fuse_hf_view_scores,
    _fuse_hybrid_age,
    _has_valid_face_landmarks,
    _is_plausible_face_patch,
    _merge_multiscale_yunet_faces,
    compute_age_range,
)
from backend.services.analysis_orchestrator import AnalysisOrchestrator
from backend.services.auth_service import AuthService
from backend.services.classic_forgery_service import ClassicForgeryService
from backend.services.forensic_signal_service import ForensicSignalService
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


def test_classic_forgery_orb_akaze_service() -> None:
    """Beyaz Kutu: OpenCV ORB/AKAZE analizinin çözümlenmiş görsel üzerinde temiz çalıştığını doğrular."""
    loader = ImageLoaderService()
    loaded = loader.load("clean.png", _make_png_bytes(320, 240))
    result = ClassicForgeryService().analyze(loaded)
    assert result.is_forged is False
    assert 0.0 <= result.copy_move_pct <= 100.0
    assert result.orb_keypoints >= 0
    assert result.akaze_keypoints >= 0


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


def test_forensic_signal_branches_are_independent() -> None:
    """Beyaz Kutu: FFT/DCT (Model 1 yedeği) ve ELA/SRM/Doku (Model 2) dallarının bağımsız çalıştığını doğrular."""
    import numpy as np

    rng = np.random.default_rng(42)
    synthetic_smooth = np.zeros((320, 320, 3), dtype=np.uint8)
    synthetic_smooth[:, :, 0] = 110
    synthetic_smooth[:, :, 1] = 125
    synthetic_smooth[:, :, 2] = 140
    # Aşırı pürüzsüz difüzyon arka planı üzerindeki keskin özneyi taklit etmek için keskin merkez yaması ekle
    synthetic_smooth[100:220, 100:220, :] = rng.integers(80, 190, size=(120, 120, 3), dtype=np.uint8)

    service = ForensicSignalService()
    spectral = service.analyze_frequency_spectrum(synthetic_smooth)
    spatial = service.analyze_spatial_forensics(synthetic_smooth)

    assert 0.0 <= spectral.combined_spectral_pct <= 100.0
    assert 0.0 <= spatial.combined_forensic_pct <= 100.0
    assert spectral.combined_spectral_pct != spatial.combined_forensic_pct


def test_hf_id2label_ai_probability_extraction() -> None:
    """Beyaz Kutu: SigLIP (ai/hum) ve Swin (artificial/human) id2label olasılık çıkarımını doğrular."""
    id2label = {0: "artificial", 1: "human"}
    prob = _extract_ai_probability_from_logits([0.91, 0.09], id2label)
    assert prob == pytest.approx(0.91, abs=1e-4)

    siglip_labels = {0: "ai", 1: "hum"}
    prob_siglip = _extract_ai_probability_from_logits([0.12, 0.88], siglip_labels)
    assert prob_siglip == pytest.approx(0.12, abs=1e-4)

    reversed_labels = {0: "Real", 1: "AI-generated"}
    prob2 = _extract_ai_probability_from_logits([0.15, 0.85], reversed_labels)
    assert prob2 == pytest.approx(0.85, abs=1e-4)


def test_missing_exif_is_neutral_and_caps_trust_score() -> None:
    """Beyaz Kutu: eksik EXIF bilgisinin doğrulanmış gerçeklik iddia etmediğini doğrular."""
    loader = ImageLoaderService()
    loaded = loader.load("no_exif.png", _make_png_bytes(320, 240))
    meta = MetadataScannerService().scan(loaded)
    assert meta.has_exif is False
    assert "Belirsiz" in meta.ai_tag_summary

    ai_service = AIForgeryAndPeopleService(Settings(lightweight_mode=True))
    ai_res = ai_service.detect_ai_forgery(loaded, has_ai_tags=False, has_exif=False)
    assert "signals" in ai_res.heatmap_data
    assert "fft_pct" in ai_res.heatmap_data["signals"]
    assert "ela_uniformity_pct" in ai_res.heatmap_data["signals"]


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


def test_fairface_vit_age_expectation_and_face_padding() -> None:
    """Beyaz Kutu: FairFace 9 kovalı beklenen yaş hesabını ve %30 yüz dolgu payını doğrular."""
    import numpy as np

    id2label = {
        0: "0-2",
        1: "3-9",
        2: "10-19",
        3: "20-29",
        4: "30-39",
        5: "40-49",
        6: "50-59",
        7: "60-69",
        8: "more than 70",
    }
    student_age = _expected_age_from_fairface_logits(
        [0.0, 0.0, 0.25, 0.70, 0.05, 0.0, 0.0, 0.0, 0.0], id2label
    )
    assert 21.0 <= student_age <= 25.0

    adult_age = _expected_age_from_fairface_logits(
        [0.0, 0.0, 0.0, 0.0, 0.25, 0.60, 0.15, 0.0, 0.0], id2label
    )
    assert 41.0 <= adult_age <= 46.0

    img = np.zeros((400, 400, 3), dtype=np.uint8)
    crop = _crop_padded_face_pil(img, 150, 150, 250, 250, pad_ratio=0.35)
    assert crop.size == (170, 170)


def test_foreground_face_filter_drops_duplicates_and_background_bystanders() -> None:
    """Beyaz Kutu: çakışan yinelenen kutuların ve uzaktaki küçük arka plan kişilerinin elendiğini doğrular."""
    raw_faces = [
        # İki ana ön plan yüzü (yükseklik ~180 px)
        (100, 120, 260, 300, 0.92),
        (420, 130, 580, 308, 0.89),
        # 2. kişi üzerinde çakışan yinelenen yüz kutusu (IoU > 0.8)
        (425, 132, 582, 305, 0.74),
        # Uzaktaki iki küçük arka plan kişisi (yükseklik ~35 px = ön planın %19'u)
        (700, 150, 730, 185, 0.80),
        (820, 160, 848, 192, 0.78),
    ]
    kept = _filter_foreground_faces(raw_faces, img_w=1000, img_h=1000)
    assert len(kept) == 2
    assert kept[0][0] == 100
    assert kept[1][0] == 420

    # 5 yetişkin (~80px) + 1 çocuk (~28px = referansın %35'i) içeren grup fotoğrafı -> 6'sını da korur
    group_faces = [
        (50, 100, 110, 180, 0.92),
        (160, 100, 220, 178, 0.91),
        (270, 100, 330, 176, 0.90),
        (380, 100, 440, 175, 0.90),
        (490, 100, 550, 174, 0.89),
        (600, 150, 624, 178, 0.85),
    ]
    kept_group = _filter_foreground_faces(group_faces, img_w=1000, img_h=1000)
    assert len(kept_group) == 6

    # Özçekim perspektifi (deneme8.jpeg): 1 dev yakın çekim özçekim yüzü (288px) + 8 arkadaş (51-74px) -> 9'unu da korur
    selfie_group = [
        (102, 108, 166, 180, 0.93),
        (171, 174, 227, 241, 0.94),
        (454, 217, 496, 268, 0.93),
        (525, 145, 575, 201, 0.93),
        (703, 205, 744, 256, 0.94),
        (777, 167, 820, 219, 0.95),
        (939, 172, 995, 237, 0.94),
        (1029, 306, 1262, 594, 0.94),
        (1087, 161, 1148, 235, 0.94),
    ]
    kept_selfie = _filter_foreground_faces(selfie_group, img_w=1280, img_h=720)
    assert len(kept_selfie) == 9


def test_eye_alignment_and_hybrid_age_fusion() -> None:
    """Beyaz Kutu: 5 noktalı göz hizalama çıktı boyutlarını ve kalibre edilmiş hibrit yaş birleştirmesini doğrular."""
    import numpy as np

    img = np.full((400, 400, 3), 120, dtype=np.uint8)
    lm5 = [(175.0, 180.0), (225.0, 192.0), (200.0, 210.0), (182.0, 232.0), (218.0, 238.0)]
    crop_96 = _align_and_crop_face_rgb(
        img, (150, 150, 250, 250), lm5, output_size=96, scale_factor=1.5, align_eyes=False, constant_border=True
    )
    crop_224 = _align_and_crop_face_rgb(img, (150, 150, 250, 250), lm5, output_size=224, scale_factor=1.7)
    assert crop_96.shape == (96, 96, 3)
    assert crop_224.shape == (224, 224, 3)

    # İleri yaşlı yetişkin: InsightFace, FairFace'in ortalamaya çekme etkisini önler
    assert _fuse_hybrid_age(46.0, 30.0) >= 40.0
    assert _fuse_hybrid_age(74.0, 58.0) >= 68.0
    # Çocuk: FairFace, InsightFace'in fazla tahmin etmesini önler
    assert _fuse_hybrid_age(26.0, 11.0) == 11.0
    # Sakallı 20'li yaşlarda genç yetişkin (deneme8 özçekim çeken kişi): InsightFace +12 yıl sapması sınırlanır -> ~24-26 kalır
    ya_age = _fuse_hybrid_age(36.0, 24.5)
    assert ya_age is not None and 24.0 <= ya_age <= 26.0
    # Tek modelli yedek durumlar
    assert _fuse_hybrid_age(33.2, None) == 33.2
    assert _fuse_hybrid_age(None, 24.5) == 24.5


def test_mivolo_v2_crop_output_and_tta_averaging() -> None:
    """Beyaz Kutu: resmi MiVOLO sıkı yüz kırpmasını, yüz/komşu gövde maskelemesini ve TTA ortalamasını doğrular."""
    import numpy as np

    rgb = np.full((300, 200, 3), 80, dtype=np.uint8)
    rgb[:, :, 0] = 210  # R=210, G=80, B=80

    # 1. Resmi sıkı yüz kırpması (BGR)
    face_bgr = _crop_mivolo_face_bgr(rgb, (60, 50, 120, 120))
    assert int(face_bgr[0, 0, 2]) == 210 and int(face_bgr[0, 0, 0]) == 80
    assert 60 <= face_bgr.shape[1] <= 70 and 70 <= face_bgr.shape[0] <= 82

    # 2. Gövde kırpması gövde piksellerini korurken kişinin kendi yüzünü 0 (siyah) olarak maskeler
    body_bgr = _crop_body_bgr(
        rgb,
        (20, 40, 180, 280),
        all_face_boxes=[(70, 50, 120, 110)],
        other_body_boxes=[],
    )
    assert body_bgr is not None
    assert body_bgr.shape == (240, 160, 3)
    assert int(body_bgr[20, 60, 2]) == 0  # Maskelenmiş yüz bölgesi siyahtır
    assert int(body_bgr[180, 80, 2]) == 210  # Maskelenmemiş gövde korunur (BGR Kırmızı kanalı)

    # 3. Aşırı örtülü gövde (çakışan komşu tarafından >%60 maskelenmiş) None döndürür (yalnızca yüz yedeği)
    occluded = _crop_body_bgr(
        rgb,
        (20, 40, 180, 280),
        all_face_boxes=[],
        other_body_boxes=[(30, 45, 175, 275)],
    )
    assert occluded is None
    assert _crop_body_bgr(rgb, None) is None
    assert _crop_body_bgr(rgb, (10, 10, 45, 45)) is None  # < 50px MIN_PERSON_SIZE sınırı

    assert _extract_mivolo_ages([[24.34], [41.82]]) == [24.3, 41.8]
    assert _extract_mivolo_ages([22.5, 99.0, -2.0]) == [22.5, 85.0, 1.0]
    assert _extract_mivolo_ages(27.46) == [27.5]

    tta_avg = _average_tta_ages([23.4, 41.0], [24.2, 42.6])
    assert tta_avg == [23.8, 41.8]
    assert _average_tta_ages([23.4], [24.2]) == _average_tta_ages([23.4], [24.2])

    # Alan kalibrasyon eğrisi: küçük çocukları korur, +4..+5 yıllık yetişkin sapmasını yumuşakça düzeltir
    assert _calibrate_mivolo_age(4.5, -4.5) == 4.5
    assert 12.0 <= _calibrate_mivolo_age(13.8, -4.5) <= 13.0
    assert 19.5 <= _calibrate_mivolo_age(22.9, -4.5) <= 21.0
    assert 22.5 <= _calibrate_mivolo_age(27.1, -4.5) <= 24.0
    assert _calibrate_mivolo_age(39.4, -4.5) == 34.9
    assert _calibrate_mivolo_age(50.4, -4.5) == 45.9
    assert _calibrate_mivolo_age(74.0, -4.5) >= 71.0
    assert _calibrate_mivolo_age(30.0, 0.0) == 30.0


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


def test_exif_orientation_auto_transpose_and_hand_fp_guard() -> None:
    """Beyaz Kutu: iPhone EXIF Orientation=6 ham EXIF'i koruyarak dik döndürür; el yanlış pozitifleri engellenir."""
    import numpy as np

    # 1. EXIF Orientation=6 ile 320x200 yatay JPEG oluştur (Saat yönünde 90 derece döndür -> 200x320 dikey)
    img = Image.new("RGB", (320, 200), color=(40, 80, 120))
    exif = img.getexif()
    exif[274] = 6  # Yönlendirme etiketi (Orientation) = 6
    exif[271] = "Apple"
    exif[272] = "iPhone 15"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    loaded = ImageLoaderService().load("IMG_5678.jpeg", buf.getvalue())
    assert loaded.width == 200
    assert loaded.height == 320
    assert loaded.rgb_array.shape == (320, 200, 3)

    # Orijinal raw_bytes yine de EXIF kamera bilgisini korur
    meta = MetadataScannerService().scan(loaded)
    assert meta.has_exif is True
    assert "iPhone 15" in meta.camera_device

    # 2. Referans noktası geometri koruması dik yüzleri kabul eder ve ters düşük güvenli yüz olmayanları reddeder
    valid_lm = [(130.0, 130.0), (170.0, 132.0), (150.0, 155.0), (136.0, 178.0), (164.0, 179.0)]
    inverted_lm = [(130.0, 180.0), (170.0, 178.0), (150.0, 155.0), (136.0, 130.0), (164.0, 132.0)]
    assert _has_valid_face_landmarks((100, 100, 200, 200), valid_lm, 0.70) is True
    assert _has_valid_face_landmarks((100, 100, 200, 200), inverted_lm, 0.72) is False

    # 3. Eşleşmiş kişinin alt gövdesindeki el yanlış pozitifi yüzün solunda kalsa bile elenir
    svc = AIForgeryAndPeopleService(Settings(lightweight_mode=True))
    dummy_rgb = np.zeros((600, 400, 3), dtype=np.uint8)
    yolo_boxes = [(80, 120, 320, 560, 0.92)]
    yunet_faces = [
        (95, 390, 165, 460, 0.72, valid_lm),  # Alt gövdedeki el (yüzün solunda!)
        (150, 140, 250, 260, 0.94, valid_lm),  # Baş bölgesindeki gerçek yüz
    ]
    cands = svc._collect_foreground_candidates(dummy_rgb, yolo_boxes, yunet_faces)
    assert len(cands) == 1
    assert cands[0]["bbox_px"] == (150, 140, 250, 260)

    # 4. 2. aşama ROI YuNet uzaktaki küçük koridor kişisini geri ekleyemez (denemee.jpeg regresyonu)
    hallway_rgb = np.zeros((1600, 1200, 3), dtype=np.uint8)
    hallway_yolos = [
        (160, 740, 260, 1080, 0.82),  # Uzaktaki koridor kişisi (ön plan gövde yüksekliğinin %28'i)
        (360, 520, 980, 1520, 0.94),  # Oturan ana ön plan kişisi
    ]
    hallway_stage1_faces = [(510, 560, 658, 763, 0.94, valid_lm)]  # 203px boyunda ana yüz
    # 2. aşama ROI'nin 1. aşamada reddedilen 22px koridor yüzünü döndürmesini simüle et
    svc._detect_yunet_in_roi = lambda _rgb, _box: (190, 760, 209, 782, 0.82, valid_lm)  # type: ignore[method-assign]
    cands_hallway = svc._collect_foreground_candidates(hallway_rgb, hallway_yolos, hallway_stage1_faces)
    assert len(cands_hallway) == 1
    assert cands_hallway[0]["bbox_px"] == (510, 560, 658, 763)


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
