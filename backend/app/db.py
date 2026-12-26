import asyncio
from collections.abc import AsyncGenerator, Generator

from fastapi import Depends
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

engine = create_engine(
    get_settings().database_url,
    pool_pre_ping=True,
    # Supabase's session pooler takes 15 clients. During a deploy that has to cover the old
    # version, the new one and the migration.
    pool_size=6,
    max_overflow=0,
    # Keeps values out of error messages, and so out of Sentry: a file name can name a player.
    hide_parameters=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

# As many as FastAPI has threads (the default of anyio, which it uses).
_turns = asyncio.Semaphore(40)


class Base(DeclarativeBase):
    pass


async def _turn() -> AsyncGenerator[None, None]:
    """Lets in no more requests than there are threads. The others wait here, without one.

    A request needs a thread more than once, and in between it keeps its connection. If the
    threads could all be taken by requests that wait for a connection, those that have one would
    never get to finish, and the whole API would stand still until the pool's 30 s are over.
    """
    async with _turns:
        yield


def get_db(_: None = Depends(_turn)) -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
