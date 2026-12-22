"""Hem Supabase Auth JWT'lerini hem de yerel JWT'leri destekleyen FastAPI bağımlılıkları."""

import logging
import uuid

from fastapi import Depends, Header
import httpx
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.exceptions import AuthenticationError
from backend.core.security import decode_access_token
from backend.db.database import get_db_session
from backend.db.models import User, UserPreference
from backend.repositories.user_repository import UserRepository

logger = logging.getLogger(__name__)


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _verify_supabase_token(token: str) -> dict | None:
    """Bir Supabase Auth erişim belirtecini GoTrue /auth/v1/user üzerinden doğrular."""
    settings = get_settings()
    base = settings.supabase_url.rstrip("/")
    api_key = settings.supabase_publishable_key.strip() or settings.supabase_service_role_key.strip()
    if not base or not api_key:
        logger.warning("Supabase Auth doğrulaması atlandı: SUPABASE_URL veya API anahtarı boş.")
        return None

    for attempt in range(2):
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(
                    f"{base}/auth/v1/user",
                    headers={"Authorization": f"Bearer {token}", "apikey": api_key},
                )
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("Supabase /auth/v1/user HTTP %s döndürdü", resp.status_code)
                return None
        except httpx.HTTPError as exc:
            logger.warning("Supabase /auth/v1/user deneme %d başarısız oldu: %s", attempt + 1, exc)
    return None


def _sync_supabase_user(session: Session, sb_user: dict) -> User | None:
    raw_id = sb_user.get("id")
    email = str(sb_user.get("email") or "").strip().lower()
    if not raw_id or not email:
        return None

    try:
        uid = uuid.UUID(str(raw_id))
    except ValueError:
        return None

    repo = UserRepository(session)
    existing = repo.get_by_id(uid)
    if existing is not None:
        return existing

    existing_by_email = repo.get_by_email(email)
    if existing_by_email is not None:
        return existing_by_email

    meta = sb_user.get("user_metadata") or {}
    full_name = str(meta.get("full_name") or email.split("@")[0]).strip()
    app_meta = sb_user.get("app_metadata") or {}
    role = "admin" if app_meta.get("role") == "admin" else "user"

    user = User(id=uid, full_name=full_name, email=email, password_hash="", role=role)
    return repo.create(user, UserPreference())


def get_optional_current_user(
    authorization: str | None = Header(default=None),
    session: Session = Depends(get_db_session),
) -> User | None:
    """Yerel JWT veya canlı Supabase Auth JWT üzerinden kimliği doğrulanmış kullanıcıyı çözümler."""
    token = _extract_bearer_token(authorization)
    if not token:
        return None

    # 1. Önce yerel JWT'yi dene (yerel çalışma/birim testleri için sıfır ağ gecikmesi)
    try:
        payload = decode_access_token(token)
        sub = payload.get("sub")
        if isinstance(sub, str):
            return UserRepository(session).get_by_id(uuid.UUID(sub))
    except (AuthenticationError, ValueError):
        pass

    # 2. Canlı Supabase Auth (/auth/v1/user) üzerinden doğrula
    sb_user = _verify_supabase_token(token)
    if sb_user is not None:
        return _sync_supabase_user(session, sb_user)

    raise AuthenticationError("Geçersiz veya süresi dolmuş oturum belirteci.")


def get_required_current_user(
    user: User | None = Depends(get_optional_current_user),
) -> User:
    """Geçerli ve kimliği doğrulanmış bir kullanıcı gerektirir."""
    if user is None:
        raise AuthenticationError("Bu işlem için giriş yapmanız gerekiyor.")
    return user
