"""3NF analyses, analysis_details, detected_persons ve detected_ai_tags için Veri Erişim Katmanı."""

from datetime import datetime, timedelta, timezone
import uuid

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, selectinload

from backend.core.exceptions import NotFoundError
from backend.db.models import Analysis, AnalysisDetail, DetectedAITag, DetectedPerson


class AnalysisRepository:
    """Görsel doğrulama kayıtlarına ait tüm sorgu ve yazma işlemlerini kapsüller."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_full_analysis(
        self,
        analysis: Analysis,
        details: AnalysisDetail,
        persons: list[DetectedPerson],
        ai_tags: list[DetectedAITag],
    ) -> Analysis:
        analysis.details = details
        analysis.persons.extend(persons)
        analysis.ai_tags.extend(ai_tags)
        self._session.add(analysis)
        self._session.commit()
        return self.get_by_report_code(analysis.report_code, user_id=analysis.user_id)

    def get_by_report_code(self, report_code: str, user_id: uuid.UUID | None = None) -> Analysis:
        stmt = (
            select(Analysis)
            .options(
                selectinload(Analysis.details),
                selectinload(Analysis.persons),
                selectinload(Analysis.ai_tags),
            )
            .where(Analysis.report_code == report_code)
        )
        if user_id is not None:
            stmt = stmt.where(Analysis.user_id == user_id)
        record = self._session.scalars(stmt).first()
        if record is None:
            raise NotFoundError(f"#{report_code} numaralı analiz kaydı bulunamadı.")
        return record

    def count_kpis(self, user_id: uuid.UUID | None = None) -> tuple[int, int, int]:
        """Geçmiş KPI kartları için (toplam, doğrulanmış, riskli) sayaçlarını döndürür."""
        base = select(func.count(Analysis.id))
        if user_id is not None:
            base = base.where(Analysis.user_id == user_id)

        total = int(self._session.scalar(base) or 0)
        verified_stmt = base.where(Analysis.is_verified.is_(True))
        verified = int(self._session.scalar(verified_stmt) or 0)
        return total, verified, total - verified

    def list_filtered(
        self,
        *,
        user_id: uuid.UUID | None = None,
        query: str = "",
        date_filter: str = "all",
        status_filter: str = "all",
        people_filter: str = "all",
        page: int = 1,
        page_size: int = 5,
    ) -> tuple[list[Analysis], int]:
        """history.html filtreleriyle eşleşen sayfalanmış analizleri ve toplam sayıyı döndürür."""
        stmt = select(Analysis).options(
            selectinload(Analysis.details),
            selectinload(Analysis.persons),
            selectinload(Analysis.ai_tags),
        )
        count_stmt = select(func.count(Analysis.id))

        conditions = []
        if user_id is not None:
            conditions.append(Analysis.user_id == user_id)

        cleaned_query = query.strip().lower()
        if cleaned_query:
            pattern = f"%{cleaned_query}%"
            conditions.append(
                func.lower(Analysis.filename).like(pattern)
                | func.lower(Analysis.report_code).like(pattern)
            )

        if status_filter == "verified":
            conditions.append(Analysis.is_verified.is_(True))
        elif status_filter == "risk":
            conditions.append(Analysis.is_verified.is_(False))

        if people_filter == "1":
            conditions.append(Analysis.person_count == 1)
        elif people_filter == "2+":
            conditions.append(Analysis.person_count >= 2)

        now = datetime.now(timezone.utc)
        date_cutoffs = {
            "today": now - timedelta(days=1),
            "week": now - timedelta(days=7),
            "month": now - timedelta(days=30),
        }
        if date_filter in date_cutoffs:
            conditions.append(Analysis.created_at >= date_cutoffs[date_filter])

        for cond in conditions:
            stmt = stmt.where(cond)
            count_stmt = count_stmt.where(cond)

        total_filtered = int(self._session.scalar(count_stmt) or 0)
        safe_page = max(1, page)
        safe_size = max(1, min(page_size, 50))
        offset = (safe_page - 1) * safe_size

        stmt = stmt.order_by(desc(Analysis.created_at)).offset(offset).limit(safe_size)
        items = list(self._session.scalars(stmt).all())
        return items, total_filtered

    def count_all(self) -> int:
        return int(self._session.scalar(select(func.count(Analysis.id))) or 0)
