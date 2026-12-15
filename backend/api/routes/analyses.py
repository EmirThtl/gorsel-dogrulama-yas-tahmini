"""Visual analysis, archive history, and forensic detail endpoints."""

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from backend.api.dependencies import get_optional_current_user
from backend.db.database import get_db_session
from backend.db.models import User
from backend.repositories.analysis_repository import AnalysisRepository
from backend.schemas.api_schemas import AnalysisRecordResponse, HistoryListResponse
from backend.services.analysis_orchestrator import AnalysisOrchestrator

router = APIRouter(prefix="/api", tags=["Analyses"])


def _get_orchestrator(session: Session = Depends(get_db_session)) -> AnalysisOrchestrator:
    return AnalysisOrchestrator(AnalysisRepository(session))


@router.post("/analyze", response_model=AnalysisRecordResponse)
async def analyze_image(
    file: UploadFile = File(...),
    mode: str = Query(default="standard", pattern="^(standard|forensic|people)$"),
    save_history: bool = Query(default=True),
    current_user: User | None = Depends(get_optional_current_user),
    orchestrator: AnalysisOrchestrator = Depends(_get_orchestrator),
) -> AnalysisRecordResponse:
    """Execute 6-stage verification pipeline and persist result to Supabase PostgreSQL."""
    raw_bytes = await file.read()
    min_conf = (
        current_user.preferences.min_person_confidence
        if current_user is not None and current_user.preferences is not None
        else None
    )
    should_save = save_history
    if current_user is not None and current_user.preferences is not None:
        should_save = current_user.preferences.save_history

    return orchestrator.run_and_persist(
        filename=file.filename or "upload.jpg",
        raw_bytes=raw_bytes,
        user_id=current_user.id if current_user is not None else None,
        analysis_mode=mode,
        save_to_db=should_save,
        min_confidence_pct=min_conf,
    )


@router.get("/analyses", response_model=HistoryListResponse)
def list_analyses(
    q: str = Query(default=""),
    date: str = Query(default="all", pattern="^(all|today|week|month)$"),
    status: str = Query(default="all", pattern="^(all|verified|risk)$"),
    people: str = Query(default="all", pattern="^(all|1|2\\+)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=5, ge=1, le=50),
    current_user: User | None = Depends(get_optional_current_user),
    orchestrator: AnalysisOrchestrator = Depends(_get_orchestrator),
) -> HistoryListResponse:
    """List filtered, paginated analyses with KPI counters from Supabase PostgreSQL."""
    return orchestrator.get_history(
        user_id=current_user.id if current_user is not None else None,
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
    orchestrator: AnalysisOrchestrator = Depends(_get_orchestrator),
) -> AnalysisRecordResponse:
    """Fetch complete forensic report by report_code (e.g. VV-2026-0042)."""
    return orchestrator.get_detail(report_code)
