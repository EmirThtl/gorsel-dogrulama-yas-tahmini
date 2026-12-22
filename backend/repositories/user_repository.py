"""users ve user_preferences tabloları için Veri Erişim Katmanı."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.db.models import User, UserPreference


class UserRepository:
    """User ve UserPreference varlıklarının kalıcılık işlemlerini kapsüller."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_id(self, user_id: uuid.UUID) -> User | None:
        stmt = (
            select(User)
            .options(selectinload(User.preferences))
            .where(User.id == user_id)
        )
        return self._session.scalars(stmt).first()

    def get_by_email(self, email: str) -> User | None:
        stmt = (
            select(User)
            .options(selectinload(User.preferences))
            .where(User.email == email.strip().lower())
        )
        return self._session.scalars(stmt).first()

    def create(self, user: User, preferences: UserPreference) -> User:
        user.email = user.email.strip().lower()
        user.preferences = preferences
        self._session.add(user)
        self._session.commit()
        self._session.refresh(user)
        return user

    def save(self, user: User) -> User:
        user.email = user.email.strip().lower()
        self._session.add(user)
        self._session.commit()
        self._session.refresh(user)
        return user
