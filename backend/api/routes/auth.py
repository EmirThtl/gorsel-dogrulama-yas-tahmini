"""Kimlik doğrulama, kullanıcı profili ve ayar uç noktaları (login.html ve settings.html)."""

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.api.dependencies import get_required_current_user
from backend.db.database import get_db_session
from backend.db.models import User
from backend.repositories.user_repository import UserRepository
from backend.schemas.api_schemas import (
    AuthResponse,
    ChangePasswordRequest,
    LoginRequest,
    RegisterRequest,
    UpdateEnginePreferencesRequest,
    UpdateProfileRequest,
    UserProfileSchema,
)
from backend.services.auth_service import AuthService

router = APIRouter(prefix="/api", tags=["Kimlik Doğrulama ve Ayarlar"])


def _get_auth_service(session: Session = Depends(get_db_session)) -> AuthService:
    return AuthService(UserRepository(session))


@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    service: AuthService = Depends(_get_auth_service),
) -> AuthResponse:
    """Supabase PostgreSQL veritabanına yeni bir kullanıcı hesabı kaydeder."""
    return service.register(payload)


@router.post("/auth/login", response_model=AuthResponse)
def login(
    payload: LoginRequest,
    service: AuthService = Depends(_get_auth_service),
) -> AuthResponse:
    """Mevcut bir kullanıcının kimliğini doğrular ve imzalı bir JWT belirteci üretir."""
    return service.login(payload)


@router.get("/users/me", response_model=UserProfileSchema)
def get_me(current_user: User = Depends(get_required_current_user)) -> UserProfileSchema:
    """Kimliği doğrulanmış kullanıcının profilini ve tercihlerini döndürür."""
    return AuthService.to_profile_schema(current_user)


@router.put("/users/me", response_model=UserProfileSchema)
def update_profile(
    payload: UpdateProfileRequest,
    current_user: User = Depends(get_required_current_user),
    service: AuthService = Depends(_get_auth_service),
) -> UserProfileSchema:
    """Profil bilgilerini ve genel uygulama tercihlerini günceller."""
    return service.update_profile(str(current_user.id), payload)


@router.put("/users/me/preferences", response_model=UserProfileSchema)
def update_engine_preferences(
    payload: UpdateEnginePreferencesRequest,
    current_user: User = Depends(get_required_current_user),
    service: AuthService = Depends(_get_auth_service),
) -> UserProfileSchema:
    """Yapay zekâ donanım politikasını ve asgari güven eşiğini günceller."""
    return service.update_engine_preferences(str(current_user.id), payload)


@router.put("/users/me/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(
    payload: ChangePasswordRequest,
    current_user: User = Depends(get_required_current_user),
    service: AuthService = Depends(_get_auth_service),
) -> None:
    """Mevcut parolayı doğrular ve Supabase üzerindeki parola özetini günceller."""
    service.change_password(str(current_user.id), payload)
