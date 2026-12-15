"""Authentication, user profile, and settings endpoints (login.html & settings.html)."""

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

router = APIRouter(prefix="/api", tags=["Auth & Settings"])


def _get_auth_service(session: Session = Depends(get_db_session)) -> AuthService:
    return AuthService(UserRepository(session))


@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    service: AuthService = Depends(_get_auth_service),
) -> AuthResponse:
    """Register a new user account in Supabase PostgreSQL."""
    return service.register(payload)


@router.post("/auth/login", response_model=AuthResponse)
def login(
    payload: LoginRequest,
    service: AuthService = Depends(_get_auth_service),
) -> AuthResponse:
    """Authenticate an existing user and issue a signed JWT token."""
    return service.login(payload)


@router.get("/users/me", response_model=UserProfileSchema)
def get_me(current_user: User = Depends(get_required_current_user)) -> UserProfileSchema:
    """Return authenticated user profile and preferences."""
    return AuthService.to_profile_schema(current_user)


@router.put("/users/me", response_model=UserProfileSchema)
def update_profile(
    payload: UpdateProfileRequest,
    current_user: User = Depends(get_required_current_user),
    service: AuthService = Depends(_get_auth_service),
) -> UserProfileSchema:
    """Update profile info and general application preferences."""
    return service.update_profile(str(current_user.id), payload)


@router.put("/users/me/preferences", response_model=UserProfileSchema)
def update_engine_preferences(
    payload: UpdateEnginePreferencesRequest,
    current_user: User = Depends(get_required_current_user),
    service: AuthService = Depends(_get_auth_service),
) -> UserProfileSchema:
    """Update AI hardware policy and minimum confidence threshold."""
    return service.update_engine_preferences(str(current_user.id), payload)


@router.put("/users/me/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(
    payload: ChangePasswordRequest,
    current_user: User = Depends(get_required_current_user),
    service: AuthService = Depends(_get_auth_service),
) -> None:
    """Verify current password and update password hash in Supabase."""
    service.change_password(str(current_user.id), payload)
