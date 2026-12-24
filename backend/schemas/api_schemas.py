"""VisionVerify AI ön yüzü ile uyumlu Pydantic v2 istek/yanıt DTO sözleşmeleri."""

from typing import Any, Literal

from pydantic import BaseModel, EmailStr, Field

# --- Kimlik Doğrulama ve Kullanıcı Ayarları DTO'ları ---


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserPreferencesSchema(BaseModel):
    auto_pdf_report: bool = True
    save_history: bool = True
    email_notifications: bool = True
    default_analysis_mode: Literal["standard", "forensic", "people"] = "standard"
    hardware_policy: Literal["auto", "cuda", "cpu"] = "auto"
    min_person_confidence: int = Field(default=35, ge=10, le=95)


class UserProfileSchema(BaseModel):
    id: str
    full_name: str
    email: str
    role: str
    avatar_url: str | None = None
    preferences: UserPreferencesSchema


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserProfileSchema


class UpdateProfileRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    auto_pdf_report: bool | None = None
    save_history: bool | None = None
    email_notifications: bool | None = None
    default_analysis_mode: Literal["standard", "forensic", "people"] | None = None


class UpdateEnginePreferencesRequest(BaseModel):
    hardware_policy: Literal["auto", "cuda", "cpu"]
    min_person_confidence: int = Field(ge=10, le=95)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=8, max_length=128)


# --- Analiz Yanıt DTO'ları (Ön Yüz Sözleşmesi ile Bire Bir Uyumlu) ---


class BBoxNormSchema(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class ClassicResultSchema(BaseModel):
    isForged: bool
    copyMovePct: float
    thresholdPct: float
    orbKeypoints: int
    akazeKeypoints: int
    matches: int
    riskLabel: str
    overlayData: dict[str, Any] = Field(default_factory=dict)


class AIResultSchema(BaseModel):
    isAi: bool
    xceptionFakePct: float
    cnnFakePct: float
    ensemblePct: float
    verdict: str
    heatmapData: dict[str, Any] = Field(default_factory=dict)


class AITagItemSchema(BaseModel):
    sourceContainer: str
    tagKey: str
    tagValue: str
    matchedTool: str
    severity: str


class MetadataResultSchema(BaseModel):
    hasExif: bool
    hasAiTag: bool
    shortStatus: str
    camera: str
    software: str
    aiTagDetail: str
    captureDate: str
    tags: list[AITagItemSchema] = Field(default_factory=list)


class PersonItemSchema(BaseModel):
    index: int
    label: str
    group: str
    age: float | None
    ageMin: int | None = None
    ageMax: int | None = None
    ageRange: str | None = None
    confidence: float
    faceDetected: bool
    bboxNorm: BBoxNormSchema


class AnalysisRecordResponse(BaseModel):
    """index.html, history.html ve details.html tarafından kullanılan birleşik analiz DTO'su."""

    id: str  # report_code (ör. VV-2026-0042)
    dbId: str
    imageUrl: str
    filename: str
    format: str
    sizeBytes: int
    width: int
    height: int
    dateLabel: str
    daysAgo: int
    sha256: str
    verified: bool
    trustScore: float
    deviceUsed: str
    processingTimeMs: int
    classic: ClassicResultSchema
    ai: AIResultSchema
    metadata: MetadataResultSchema
    persons: list[PersonItemSchema]
    demographics: str
    forensicSummary: str
    ai_decision_summary: str = ""
    ai_evidence: list[str] = Field(default_factory=list)


class HistoryKpiSchema(BaseModel):
    total: int
    verified: int
    risk: int


class HistoryListResponse(BaseModel):
    kpi: HistoryKpiSchema
    page: int
    page_size: int
    total_filtered: int
    total_pages: int
    items: list[AnalysisRecordResponse]


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    database_dialect: str
    app_name: str
    app_version: str
    active_device: str
    fp16_enabled: bool
    lightweight_mode: bool
    gpu_name: str | None = None
    vram_total_mb: float | None = None
    vram_allocated_mb: float | None = None
    loaded_models: list[str]
