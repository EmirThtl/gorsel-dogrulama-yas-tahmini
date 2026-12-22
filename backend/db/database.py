"""Supabase PostgreSQL ve SQLite yedeğini destekleyen SQLAlchemy 2.0 veritabanı motoru."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.core.config import PROJECT_ROOT, get_settings


class Base(DeclarativeBase):
    """Tüm 3NF ORM varlıkları için temel deklaratif sınıf."""


def normalize_database_url(raw_url: str) -> str:
    """PostgreSQL URL'lerini psycopg v3 sürücüsüne uyarlar ve göreli SQLite yollarını çözümler."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]

    sqlite_prefix = "sqlite:///"
    if url.startswith(sqlite_prefix) and url != "sqlite:///:memory:":
        db_path = Path(url[len(sqlite_prefix) :])
        if not db_path.is_absolute():
            db_path = PROJECT_ROOT / db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"{sqlite_prefix}{db_path.as_posix()}"

    return url


def _enable_sqlite_foreign_keys(dbapi_connection: object, _record: object) -> None:
    cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def build_engine(database_url: str | None = None) -> Engine:
    """Supabase veya SQLite için uygun havuzlu bir SQLAlchemy motoru oluşturur."""
    url = normalize_database_url(database_url or get_settings().database_url)
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(
        url,
        connect_args=connect_args,
        pool_pre_ping=not is_sqlite,
        future=True,
    )
    if is_sqlite:
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Gecikmeli olarak oluşturulan genel SQLAlchemy motorunu döndürür."""
    global _engine
    if _engine is None:
        _engine = build_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Gecikmeli olarak oluşturulan genel oturum fabrikasını döndürür."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _session_factory


def reset_engine_for_testing(engine: Engine | None = None) -> None:
    """Birim testlerinde veritabanı motoru ve oturum fabrikasını geçersiz kılar."""
    global _engine, _session_factory
    _engine = engine
    _session_factory = (
        sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
        if engine is not None
        else None
    )


def init_db(engine: Engine | None = None) -> None:
    """Yerel SQLite ile çalışırken tabloların oluşmasını sağlar (Supabase göç betiklerini kullanır)."""
    import backend.db.models  # noqa: F401

    target = engine or get_engine()
    if str(target.url).startswith("sqlite"):
        Base.metadata.create_all(bind=target)


def get_db_session() -> Generator[Session, None, None]:
    """Kapsamlı bir SQLAlchemy oturumu sağlayan FastAPI bağımlılığı."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
