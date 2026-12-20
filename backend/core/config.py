"""Centralized 12-Factor configuration for local RTX 3050 and Render + Supabase cloud."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="VisionVerify AI API")
    app_version: str = Field(default="1.0.0")
    app_env: str = Field(default="development")
    cors_origins: str = Field(
        default="https://emirthtl.me,https://www.emirthtl.me,https://emirthtl.github.io,http://localhost:8000,http://127.0.0.1:8000,http://localhost:5500,http://127.0.0.1:5500"
    )

    # Database & Supabase Storage / Auth
    database_url: str = Field(default="sqlite:///data/visionverify.db")
    supabase_url: str = Field(default="https://tepfxzqxaeaqvcutxaga.supabase.co")
    supabase_publishable_key: str = Field(default="sb_publishable_ZrwibjDifqoSXdyjQkLLZg_3GoMOCs3")
    supabase_service_role_key: str = Field(default="")
    supabase_storage_bucket: str = Field(default="analysis-images")

    # Auth / JWT
    jwt_secret_key: str = Field(default="change-me-in-production-visionverify-secret-key")
    jwt_algorithm: str = Field(default="HS256")
    jwt_expire_minutes: int = Field(default=60 * 24 * 7, ge=15)

    # Hardware & AI Memory Strategy (RTX 3050 4 GB VRAM / Render 512 MB RAM)
    device_mode: Literal["auto", "cuda", "cpu"] = Field(default="auto")
    use_fp16: bool = Field(default=True)
    lightweight_mode: bool = Field(default=False)
    cpu_num_threads: int = Field(default=2, ge=1, le=16)

    # Upload & Vision Limits
    max_upload_mb: int = Field(default=15, ge=1, le=50)
    classic_forgery_max_side: int = Field(default=1024, ge=320, le=2048)
    classic_forgery_threshold_pct: float = Field(default=15.0, ge=1.0, le=90.0)
    ai_forgery_threshold_pct: float = Field(default=45.0, ge=10.0, le=95.0)
    person_confidence_threshold: float = Field(default=0.35, ge=0.1, le=0.95)

    # Model Files & Pretrained Identifiers (CPU-friendly on 4 GB RAM VDS)
    weights_dir: str = Field(default="weights")
    yolo_model_name: str = Field(default="yolov8n.pt")
    yunet_repo_id: str = Field(default="opencv/face_detection_yunet")
    yunet_filename: str = Field(default="face_detection_yunet_2023mar.onnx")
    insightface_age_repo_id: str = Field(default="bes-dev/roop")
    insightface_age_filename: str = Field(default="buffalo_l/genderage.onnx")
    ai_detector_model_id: str = Field(default="wiltodelta/ai-image-detector")
    ai_secondary_model_id: str = Field(default="Organika/sdxl-detector")
    xception_model_id: str = Field(default="xception")
    mivolo_model_id: str = Field(default="iitolstykh/mivolo_v2")
    mivolo_tta_max_faces: int = Field(default=3, ge=0, le=20)
    mivolo_age_calibration_offset: float = Field(default=-4.5, ge=-10.0, le=10.0)
    age_model_id: str = Field(default="nateraw/vit-age-classifier")

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload payload in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        raw = self.cors_origins.strip()
        if raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def frontend_dir(self) -> Path:
        """Absolute path to static frontend directory."""
        return PROJECT_ROOT / "frontend"

    @property
    def resolved_weights_dir(self) -> Path:
        """Absolute path to weights directory."""
        path = Path(self.weights_dir)
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
