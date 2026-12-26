import uuid

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect, text

from app.db import Base, SessionLocal, engine
from app.models import Video


def _unprotected(conn) -> list[str]:
    """Everything in the database that shows rows without row level security.

    Views count too. They can't have it, and by default they show what their owner may see, so
    one would need thought.
    """
    return conn.scalars(
        text(
            "SELECT relname FROM pg_class WHERE relnamespace = 'public'::regnamespace"
            " AND relkind IN ('r', 'p', 'f', 'v', 'm') AND NOT relrowsecurity ORDER BY relname"
        )
    ).all()


def test_migrations_match_models():
    """Fails when a model changes without a new migration."""
    with engine.connect() as conn:
        assert compare_metadata(MigrationContext.configure(conn), Base.metadata) == []


def test_every_table_has_row_level_security():
    """If this fails for a new table, add to the migration that creates it:

    op.execute("ALTER TABLE <name> ENABLE ROW LEVEL SECURITY")
    """
    with engine.connect() as conn:
        assert _unprotected(conn) == []


def test_only_the_owner_sees_rows():
    """The API's role at Supabase owns the tables but is no superuser, unlike the one that runs
    these tests. So this hands the tables to an ordinary role, and lets another one, with every
    grant there is, look at them. None of it is committed, the two roles included."""
    owner, reader = (f"nextup_{role}_{uuid.uuid4().hex}" for role in ("owner", "reader"))
    tables = [*(t.name for t in Base.metadata.sorted_tables), "alembic_version"]
    with SessionLocal() as db:
        if not db.scalar(text("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")):
            pytest.skip("only a superuser, as in CI, can hand tables to other roles")
        db.add(Video(storage_key="film"))
        db.flush()
        db.execute(text(f"CREATE ROLE {owner}"))
        db.execute(text(f"CREATE ROLE {reader}"))
        db.execute(text(f"GRANT ALL ON SCHEMA public TO {owner}, {reader}"))
        for table in tables:
            db.execute(text(f"ALTER TABLE {table} OWNER TO {owner}"))
        db.execute(text(f"GRANT ALL ON ALL TABLES IN SCHEMA public TO {reader}"))

        def seen_by(role: str) -> dict[str, int]:
            db.execute(text(f"SET LOCAL ROLE {role}"))
            counts = {t: db.scalar(text(f"SELECT count(*) FROM {t}")) for t in tables}
            db.execute(text("RESET ROLE"))
            return counts

        nothing = dict.fromkeys(tables, 0)
        assert seen_by(owner) == {**nothing, "videos": 1, "alembic_version": 1}
        assert seen_by(reader) == nothing


def test_downgrade_base_then_upgrade_head(alembic_cfg):
    command.downgrade(alembic_cfg, "base")
    with engine.connect() as conn:
        assert inspect(conn).get_table_names() == ["alembic_version"]
        assert _unprotected(conn) == ["alembic_version"]
    command.upgrade(alembic_cfg, "head")
    with engine.connect() as conn:
        assert set(inspect(conn).get_table_names()) >= {t.name for t in Base.metadata.sorted_tables}
        assert _unprotected(conn) == []
