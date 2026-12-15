"""Shared FastAPI dependencies for authentication and database sessions."""

import uuid

from fastapi import Depends, Header
from sqlalchemy.orm import Session

from backend.core.exceptions import AuthenticationError
from backend.core.security import decode_access_token
from backend.db.database import get_db_session
from backend.db.models import User
from backend.repositories.user_repository import UserRepository


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def get_optional_current_user(
    authorization: str | None = Header(default=None),
    session: Session = Depends(get_db_session),
) -> User | None:
    """Resolve authenticated User when Bearer JWT is supplied, otherwise return None."""
    token = _extract_bearer_token(authorization)
    if not token:
        return None

    payload = decode_access_token(token)
    sub = payload.get("sub")
    if not isinstance(sub, str):
        return None

    try:
        uid = uuid.UUID(sub)
    except ValueError:
        return None

    return UserRepository(session).get_by_id(uid)


def get_required_current_user(
    user: User | None = Depends(get_optional_current_user),
) -> User:
    """Require a valid Bearer JWT and return the active User entity."""
    if user is None:
        raise AuthenticationError("Bu işlem için giriş yapmanız gerekiyor.")
    return user
