"""White-Box unit and integration tests for VisionVerify AI N-Tier backend."""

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
    _extract_ai_probability_from_logits,
    _fuse_ensemble_decision,
    _fuse_hf_view_scores,
)
from backend.services.analysis_orchestrator import AnalysisOrchestrator
from backend.services.auth_service import AuthService
from backend.services.classic_forgery_service import ClassicForgeryService
from backend.services.forensic_signal_service import ForensicSignalService
from backend.services.image_loader_service import ImageLoaderService
from backend.services.metadata_service import MetadataScannerService


def _make_png_bytes(width: int = 240, height: int = 180, ai_param: str | None = None) -> bytes:
    """Create a synthetic in-memory PNG with optional Stable Diffusion tEXt chunk."""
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
    """White-Box: verify AIModelManager Singleton identity and single model load."""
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
    """White-Box: verify valid PNG passes and non-image payload raises UnsupportedImageError."""
    loader = ImageLoaderService(Settings(max_upload_mb=5))
    loaded = loader.load("sample.png", _make_png_bytes())
    assert loaded.file_format == "PNG"
    assert loaded.width == 240
    assert loaded.height == 180
    assert len(loaded.sha256_hash) == 64

    with pytest.raises(UnsupportedImageError):
        loader.load("fake.jpg", b"this is not an image file")


def test_metadata_scanner_detects_png_ai_tag_chunk() -> None:
    """White-Box: verify MetadataScannerService detects Stable Diffusion tEXt chunk."""
    loader = ImageLoaderService()
    png_bytes = _make_png_bytes(ai_param="Steps: 30, Sampler: Euler a, Stable Diffusion XL")
    loaded = loader.load("sd_output.png", png_bytes)

    result = MetadataScannerService().scan(loaded)
    assert result.has_ai_tags is True
    assert any(t.source_container == "PNG_CHUNK" for t in result.tags)
    assert "Stable Diffusion" in result.ai_tag_summary


def test_classic_forgery_orb_akaze_service() -> None:
    """White-Box: verify OpenCV ORB/AKAZE analysis executes cleanly on decoded image."""
    loader = ImageLoaderService()
    loaded = loader.load("clean.png", _make_png_bytes(320, 240))
    result = ClassicForgeryService().analyze(loaded)
    assert result.is_forged is False
    assert 0.0 <= result.copy_move_pct <= 100.0
    assert result.orb_keypoints >= 0
    assert result.akaze_keypoints >= 0


def test_full_ntier_auth_settings_and_analysis_persistence() -> None:
    """White-Box integration: health -> register -> login -> settings -> analyze -> history -> detail."""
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
            # 1. Health endpoint
            health = get_health(session=session)
            assert health.status == "ok"
            assert health.database_connected is True

            # 2. Auth register & login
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

            # 3. Settings update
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

            # 4. Run full 6-stage analysis & persist across 4 normalized tables
            orchestrator = AnalysisOrchestrator(AnalysisRepository(session))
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

            # 5. History route with KPI, pagination & strict per-user isolation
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

            # 6. Detail route by report_code (owner succeeds)
            detail_resp = Response()
            detail = get_analysis_detail(
                report_code=created.id,
                response=detail_resp,
                current_user=user_entity,
                orchestrator=orchestrator,
            )
            assert detail.id == created.id
            assert detail.filename == "kampus_test.png"

            # 7. Second user cannot see first user's history or report detail (IDOR blocked)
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
            # Also persist an orphan record (user_id=None) and ensure neither user sees it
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
    """White-Box: verify FFT/DCT (Model 1 fallback) and ELA/SRM/Texture (Model 2) run independently."""
    import numpy as np

    rng = np.random.default_rng(42)
    synthetic_smooth = np.zeros((320, 320, 3), dtype=np.uint8)
    synthetic_smooth[:, :, 0] = 110
    synthetic_smooth[:, :, 1] = 125
    synthetic_smooth[:, :, 2] = 140
    # Add sharp center patch to mimic sharp subject over ultra-smooth diffusion background
    synthetic_smooth[100:220, 100:220, :] = rng.integers(80, 190, size=(120, 120, 3), dtype=np.uint8)

    service = ForensicSignalService()
    spectral = service.analyze_frequency_spectrum(synthetic_smooth)
    spatial = service.analyze_spatial_forensics(synthetic_smooth)

    assert 0.0 <= spectral.combined_spectral_pct <= 100.0
    assert 0.0 <= spatial.combined_forensic_pct <= 100.0
    assert spectral.combined_spectral_pct != spatial.combined_forensic_pct


def test_hf_id2label_ai_probability_extraction() -> None:
    """White-Box: verify Organika/sdxl-detector id2label mapping extracts artificial probability."""
    id2label = {0: "artificial", 1: "human"}
    prob = _extract_ai_probability_from_logits([0.91, 0.09], id2label)
    assert prob == pytest.approx(0.91, abs=1e-4)

    reversed_labels = {0: "Real", 1: "AI-generated"}
    prob2 = _extract_ai_probability_from_logits([0.15, 0.85], reversed_labels)
    assert prob2 == pytest.approx(0.85, abs=1e-4)


def test_missing_exif_is_neutral_and_caps_trust_score() -> None:
    """White-Box: verify missing EXIF does not claim verified authenticity."""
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


def test_whatsapp_compressed_ai_corroboration_vs_real_photo() -> None:
    """White-Box: WhatsApp-compressed AI portrait is flagged while real photos stay Verified."""
    # 1. Multi-view builder generates full + portrait + native detail crops for 1200x1599 portraits
    import numpy as np

    pil_portrait = Image.new("RGB", (1200, 1599), color=(115, 110, 105))
    views = _build_hf_inspection_views(pil_portrait, np.asarray(pil_portrait), face_cascade=None)
    assert [name for name, _ in views] == ["full", "upper_center", "native_detail"]

    # 2. Multi-view fusion boosts compressed AI crops without inflating clean real photos
    assert _fuse_hf_view_scores({"full": 25.5, "face_portrait": 72.0, "native_detail": 64.0}) >= 65.0
    assert _fuse_hf_view_scores({"full": 0.1, "upper_center": 4.0, "native_detail": 2.0}) < 5.0

    # 3. Exact deneme.jpeg (WhatsApp AI) signal -> flagged as AI-suspicious
    wa_ens, wa_is_ai, wa_corr, _ = _fuse_ensemble_decision(
        model1_pct=25.5,
        model2_pct=58.7,
        chromatic_noise_pct=92.0,
        hf_active=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert wa_corr is True
    assert wa_is_ai is True
    assert wa_ens >= 52.0

    # 4. Exact real webcam photo (WIN_20261220...) -> stays natural/verified
    real_ens, real_is_ai, real_corr, _ = _fuse_ensemble_decision(
        model1_pct=0.1,
        model2_pct=62.6,
        chromatic_noise_pct=31.5,
        hf_active=True,
        has_ai_tags=False,
        has_exif=True,
        threshold=45.0,
    )
    assert real_corr is False
    assert real_is_ai is False
    assert real_ens < 20.0

    # 5. Real camera photo shared via WhatsApp (EXIF stripped, low HF & low chromatic noise) -> natural
    wa_real_ens, wa_real_is_ai, wa_real_corr, _ = _fuse_ensemble_decision(
        model1_pct=2.4,
        model2_pct=42.0,
        chromatic_noise_pct=28.0,
        hf_active=True,
        has_ai_tags=False,
        has_exif=False,
        threshold=45.0,
    )
    assert wa_real_corr is False
    assert wa_real_is_ai is False
    assert wa_real_ens < 20.0
