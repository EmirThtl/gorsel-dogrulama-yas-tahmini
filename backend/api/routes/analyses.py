"""Görsel analiz, arşiv geçmişi ve adli detay uç noktaları (kullanıcı bazında sıkı şekilde izole)."""

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile
from sqlalchemy.orm import Session

from backend.api.dependencies import get_required_current_user
from backend.db.database import get_db_session
from backend.db.models import User
from backend.repositories.analysis_repository import AnalysisRepository
from backend.schemas.api_schemas import AnalysisRecordResponse, HistoryListResponse
from backend.services.analysis_orchestrator import AnalysisOrchestrator

router = APIRouter(prefix="/api", tags=["Analizler"])


def _get_orchestrator(session: Session = Depends(get_db_session)) -> AnalysisOrchestrator:
    return AnalysisOrchestrator(AnalysisRepository(session))


def _set_private_no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Vary"] = "Authorization"


@router.post("/analyze", response_model=AnalysisRecordResponse)
async def analyze_image(
    file: UploadFile = File(...),
    mode: str = Query(default="standard", pattern="^(standard|forensic|people)$"),
    save_history: bool = Query(default=True),
    current_user: User = Depends(get_required_current_user),
    orchestrator: AnalysisOrchestrator = Depends(_get_orchestrator),
) -> AnalysisRecordResponse:
    """6 aşamalı doğrulama hattını çalıştırır ve sonucu oturum açmış kullanıcı adına kaydeder."""
    raw_bytes = await file.read()
    min_conf = (
        current_user.preferences.min_person_confidence
        if current_user.preferences is not None
        else None
    )
    should_save = (
        current_user.preferences.save_history
        if current_user.preferences is not None
        else save_history
    )

    return orchestrator.run_and_persist(
        filename=file.filename or "upload.jpg",
        raw_bytes=raw_bytes,
        user_id=current_user.id,
        analysis_mode=mode,
        save_to_db=should_save,
        min_confidence_pct=min_conf,
    )


@router.get("/analyses", response_model=HistoryListResponse)
def list_analyses(
    response: Response,
    q: str = Query(default=""),
    date: str = Query(default="all", pattern="^(all|today|week|month)$"),
    status: str = Query(default="all", pattern="^(all|verified|risk)$"),
    people: str = Query(default="all", pattern="^(all|1|2\\+)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=5, ge=1, le=50),
    current_user: User = Depends(get_required_current_user),
    orchestrator: AnalysisOrchestrator = Depends(_get_orchestrator),
) -> HistoryListResponse:
    """Yalnızca kimliği doğrulanmış kullanıcıya ait filtrelenmiş ve sayfalanmış analizleri listeler."""
    _set_private_no_store(response)
    return orchestrator.get_history(
        user_id=current_user.id,
        query=q,
        date_filter=date,
        status_filter=status,
        people_filter=people,
        page=page,
        page_size=page_size,
    )


@router.get("/analyses/{report_code}", response_model=AnalysisRecordResponse)
def get_analysis_detail(
    report_code: str,
    response: Response,
    current_user: User = Depends(get_required_current_user),
    orchestrator: AnalysisOrchestrator = Depends(_get_orchestrator),
) -> AnalysisRecordResponse:
    """Yalnızca kimliği doğrulanmış kullanıcıya ait eksiksiz adli raporu report_code ile getirir."""
    _set_private_no_store(response)
    return orchestrator.get_detail(report_code, user_id=current_user.id)
