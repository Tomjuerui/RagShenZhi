from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def _driver_url(raw: str) -> str:
    if raw.startswith("postgresql://"):  # SQLAlchemy 需要显式驱动后缀
        return raw.replace("postgresql://", "postgresql+psycopg://", 1)
    return raw


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    database_url = get_settings().database_url.get_secret_value()
    return create_engine(_driver_url(database_url), pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
