"""6 Supabase PostgreSQL tablosuyla bire bir eşleşen SQLAlchemy 2.0 ORM modelleri."""

from datetime import datetime, timezone
from decimal import Decimal
import uuid

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.database import Base

UUIDType = Uuid(as_uuid=True)
JSONType = JSONB().with_variant(JSON(), "sqlite")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> uuid.UUID:
    return uuid.uuid4()


class User(Base):
    """Kayıtlı kullanıcı hesabı (public.users)."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True, default=_new_uuid)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="user")
    avatar_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    preferences: Mapped["UserPreference | None"] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserPreference(Base):
    """Kullanıcı başına uygulama ve çıkarım tercihleri (public.user_preferences)."""

    __tablename__ = "user_preferences"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    auto_pdf_report: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    save_history: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    email_notifications: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    default_analysis_mode: Mapped[str] = mapped_column(String(20), nullable=False, default="standard")
    hardware_policy: Mapped[str] = mapped_column(String(10), nullable=False, default="auto")
    min_person_confidence: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=35)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )

    user: Mapped[User] = relationship(back_populates="preferences")


class Analysis(Base):
    """Birincil görsel analiz kaydı (public.analyses)."""

    __tablename__ = "analyses"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True, default=_new_uuid)
    report_code: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUIDType, ForeignKey("users.id", ondelete="CASCADE"), nullable=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    image_url: Mapped[str] = mapped_column(Text, nullable=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    trust_score: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False)
    person_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    faces_detected: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    has_exif: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_ai_tags: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_short_status: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    analysis_mode: Mapped[str] = mapped_column(String(20), nullable=False, default="standard")
    device_used: Mapped[str] = mapped_column(String(20), nullable=False, default="cpu")
    processing_time_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)

    user: Mapped[User | None] = relationship(back_populates="analyses")
    details: Mapped["AnalysisDetail | None"] = relationship(
        back_populates="analysis", uselist=False, cascade="all, delete-orphan"
    )
    persons: Mapped[list["DetectedPerson"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="DetectedPerson.person_index",
    )
    ai_tags: Mapped[list["DetectedAITag"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="DetectedAITag.id",
    )


class AnalysisDetail(Base):
    """Derin adli analiz metrikleri ve JSONB katman verileri (public.analysis_details)."""

    __tablename__ = "analysis_details"

    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType, ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True
    )
    classic_is_forged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    classic_copy_move_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    classic_threshold_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=15)
    classic_orb_keypoints: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    classic_akaze_keypoints: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    classic_matched_points: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    classic_risk_label: Mapped[str] = mapped_column(String(80), nullable=False, default="Çok Düşük Risk")
    classic_overlay_data: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)

    ai_is_generated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    xception_fake_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    custom_cnn_fake_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    ai_ensemble_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False, default=0)
    ai_verdict: Mapped[str] = mapped_column(String(160), nullable=False, default="")
    heatmap_overlay_data: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)

    camera_device: Mapped[str] = mapped_column(String(180), nullable=False, default="Bilinmiyor")
    software_traces: Mapped[str] = mapped_column(String(255), nullable=False, default="Bulunmadı")
    ai_tag_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    original_capture_date: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_metadata: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)

    demographics_summary: Mapped[str] = mapped_column(String(180), nullable=False, default="")
    forensic_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")

    analysis: Mapped[Analysis] = relationship(back_populates="details")


class DetectedPerson(Base):
    """Kişi bazlı normalleştirilmiş sınırlayıcı kutu ve yaş tahmini (public.detected_persons)."""

    __tablename__ = "detected_persons"
    __table_args__ = (UniqueConstraint("analysis_id", "person_index", name="uq_analysis_person_index"),)

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType, ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False
    )
    person_index: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    person_label: Mapped[str] = mapped_column(String(40), nullable=False)
    age_group: Mapped[str] = mapped_column(String(60), nullable=False, default="Bilinmiyor")
    estimated_age: Mapped[Decimal | None] = mapped_column(Numeric(4, 1), nullable=True)
    detection_confidence: Mapped[Decimal] = mapped_column(Numeric(5, 2), nullable=False)
    face_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    bbox_x1: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    bbox_y1: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    bbox_x2: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    bbox_y2: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    face_crop_url: Mapped[str | None] = mapped_column(Text, nullable=True)

    analysis: Mapped[Analysis] = relationship(back_populates="persons")


class DetectedAITag(Base):
    """Normalleştirilmiş yapay zekâ üstveri (metadata) etiket kanıtları (public.detected_ai_tags)."""

    __tablename__ = "detected_ai_tags"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType, ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False
    )
    source_container: Mapped[str] = mapped_column(String(32), nullable=False)
    tag_key: Mapped[str] = mapped_column(String(128), nullable=False)
    tag_value: Mapped[str] = mapped_column(Text, nullable=False)
    matched_tool: Mapped[str] = mapped_column(String(80), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="high")

    analysis: Mapped[Analysis] = relationship(back_populates="ai_tags")
