"""Sağlık kontrolü, Supabase veritabanı bağlantısı ve donanım telemetrisi uç noktası."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.model_manager import AIModelManager
from backend.db.database import get_db_session
from backend.schemas.api_schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["Sağlık"])


@router.get("/health", response_model=HealthResponse)
def get_health(session: Session = Depends(get_db_session)) -> HealthResponse:
    """Veritabanı bağlantısını doğrular ve GPU/CPU telemetrisini sunar."""
    settings = get_settings()
    manager = AIModelManager.get_instance(settings)

    db_ok = False
    dialect = "unknown"
    try:
        session.execute(text("SELECT 1"))
        db_ok = True
        dialect = session.bind.dialect.name if session.bind is not None else "unknown"
    except Exception:  # noqa: BLE001
        db_ok = False

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        database_connected=db_ok,
        database_dialect=dialect,
        app_name=settings.app_name,
        app_version=settings.app_version,
        **manager.telemetry(),
    )
