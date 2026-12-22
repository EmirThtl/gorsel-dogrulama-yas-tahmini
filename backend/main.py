"""Yerel RTX 3050 ve Render + Supabase bulut ortamı için FastAPI uygulama giriş noktası."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes.analyses import router as analyses_router
from backend.api.routes.auth import router as auth_router
from backend.api.routes.health import router as health_router
from backend.core.config import get_settings
from backend.core.exceptions import register_exception_handlers
from backend.core.model_manager import AIModelManager
from backend.db.database import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Yerel veritabanı yedeğini (SQLite ise) ve Singleton AIModelManager örneğini başlatır."""
    settings = get_settings()
    init_db()
    manager = AIModelManager.get_instance(settings)
    yield
    manager.release_all()


def create_app() -> FastAPI:
    """CORS ve çok katmanlı yönlendiriciler ile FastAPI uygulamasını oluşturur ve yapılandırır."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="VisionVerify AI — Görsel Doğrulama, Yaş Tahmini ve Adli Analiz API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(analyses_router)

    frontend_dir = settings.frontend_dir
    if frontend_dir.exists() and (frontend_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
