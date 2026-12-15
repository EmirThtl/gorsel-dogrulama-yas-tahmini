"""Authentication, user profile, and preference management service."""

import uuid

from backend.core.exceptions import AuthenticationError, ConflictError, NotFoundError
from backend.core.security import create_access_token, hash_password, verify_password
from backend.db.models import User, UserPreference
from backend.repositories.user_repository import UserRepository
from backend.schemas.api_schemas import (
    AuthResponse,
    ChangePasswordRequest,
    LoginRequest,
    RegisterRequest,
    UpdateEnginePreferencesRequest,
    UpdateProfileRequest,
    UserPreferencesSchema,
    UserProfileSchema,
)


class AuthService:
    """Business logic for login.html and settings.html backed by Supabase PostgreSQL."""

    def __init__(self, user_repo: UserRepository) -> None:
        self._repo = user_repo

    @staticmethod
    def to_profile_schema(user: User) -> UserProfileSchema:
        prefs = user.preferences
        prefs_dto = UserPreferencesSchema(
            auto_pdf_report=prefs.auto_pdf_report if prefs else True,
            save_history=prefs.save_history if prefs else True,
            email_notifications=prefs.email_notifications if prefs else True,
            default_analysis_mode=prefs.default_analysis_mode if prefs else "standard",
            hardware_policy=prefs.hardware_policy if prefs else "auto",
            min_person_confidence=prefs.min_person_confidence if prefs else 35,
        )
        return UserProfileSchema(
            id=str(user.id),
            full_name=user.full_name,
            email=user.email,
            role=user.role,
            avatar_url=user.avatar_url,
            preferences=prefs_dto,
        )

    def register(self, payload: RegisterRequest) -> AuthResponse:
        existing = self._repo.get_by_email(payload.email)
        if existing is not None:
            raise ConflictError("Bu e-posta adresi ile kayıtlı bir hesap zaten var.")

        user = User(
            full_name=payload.full_name.strip(),
            email=payload.email.strip().lower(),
            password_hash=hash_password(payload.password),
            role="user",
        )
        prefs = UserPreference()
        saved = self._repo.create(user, prefs)
        token = create_access_token(str(saved.id), saved.email)
        return AuthResponse(access_token=token, user=self.to_profile_schema(saved))

    def login(self, payload: LoginRequest) -> AuthResponse:
        user = self._repo.get_by_email(payload.email)
        if user is None or not verify_password(payload.password, user.password_hash):
            raise AuthenticationError("E-posta adresi veya şifre hatalı.")
        if not user.is_active:
            raise AuthenticationError("Hesap devre dışı bırakılmış.")

        token = create_access_token(str(user.id), user.email)
        return AuthResponse(access_token=token, user=self.to_profile_schema(user))

    def get_user(self, user_id: str) -> User:
        try:
            uid = uuid.UUID(user_id)
        except ValueError as exc:
            raise AuthenticationError("Geçersiz kullanıcı kimliği.") from exc

        user = self._repo.get_by_id(uid)
        if user is None:
            raise NotFoundError("Kullanıcı bulunamadı.")
        return user

    def update_profile(self, user_id: str, payload: UpdateProfileRequest) -> UserProfileSchema:
        user = self.get_user(user_id)
        normalized_email = payload.email.strip().lower()
        if normalized_email != user.email:
            owner = self._repo.get_by_email(normalized_email)
            if owner is not None and owner.id != user.id:
                raise ConflictError("Bu e-posta adresi başka bir hesap tarafından kullanılıyor.")

        user.full_name = payload.full_name.strip()
        user.email = normalized_email

        if user.preferences is None:
            user.preferences = UserPreference(user_id=user.id)

        if payload.auto_pdf_report is not None:
            user.preferences.auto_pdf_report = payload.auto_pdf_report
        if payload.save_history is not None:
            user.preferences.save_history = payload.save_history
        if payload.email_notifications is not None:
            user.preferences.email_notifications = payload.email_notifications
        if payload.default_analysis_mode is not None:
            user.preferences.default_analysis_mode = payload.default_analysis_mode

        saved = self._repo.save(user)
        return self.to_profile_schema(saved)

    def update_engine_preferences(
        self, user_id: str, payload: UpdateEnginePreferencesRequest
    ) -> UserProfileSchema:
        user = self.get_user(user_id)
        if user.preferences is None:
            user.preferences = UserPreference(user_id=user.id)

        user.preferences.hardware_policy = payload.hardware_policy
        user.preferences.min_person_confidence = payload.min_person_confidence
        saved = self._repo.save(user)
        return self.to_profile_schema(saved)

    def change_password(self, user_id: str, payload: ChangePasswordRequest) -> None:
        user = self.get_user(user_id)
        if not verify_password(payload.current_password, user.password_hash):
            raise AuthenticationError("Mevcut şifreniz doğrulanamadı.")
        user.password_hash = hash_password(payload.new_password)
        self._repo.save(user)
