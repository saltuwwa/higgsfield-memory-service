"""Database engine and session factory.

Async **psycopg 3** requires ``register_vector_async`` + ``dbapi_connection.run_async(...)``
(see pgvector README — sync ``register_vector`` is only for blocking connections).
"""

from collections.abc import AsyncGenerator

import psycopg
from pgvector.psycopg import register_vector_async
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import settings
from src.models import Base


def _libpq_dsn() -> str:
    """``postgresql+psycopg://...`` → ``postgresql://...`` for libpq / psycopg direct connect."""
    u = settings.database_url
    for prefix in ("postgresql+psycopg://", "postgresql+asyncpg://"):
        if u.startswith(prefix):
            return "postgresql://" + u.split("://", 1)[1]
    return u


async def ensure_vector_extension() -> None:
    """Run **before** any SQLAlchemy pooled connection: pool ``connect`` registers pgvector types,
    which requires the ``vector`` extension to already exist in the database.
    """
    async with await psycopg.AsyncConnection.connect(_libpq_dsn(), autocommit=True) as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
)


@event.listens_for(engine.sync_engine, "connect")
def _register_pgvector(dbapi_connection, _connection_record) -> None:
    dbapi_connection.run_async(register_vector_async)


AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
