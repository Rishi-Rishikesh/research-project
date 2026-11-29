"""SQLAlchemy engine and session lifecycle."""

import os
from collections.abc import Iterator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker


def database_url() -> str:
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not configured; copy .env.example to .env and set credentials")
    return url


def make_engine(url: str | None = None, **kwargs) -> Engine:
    options = {"pool_pre_ping": True, "pool_recycle": 1800, **kwargs}
    if (url or "").startswith("sqlite"):
        options.setdefault("connect_args", {"check_same_thread": False})
    return create_engine(url or database_url(), **options)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
