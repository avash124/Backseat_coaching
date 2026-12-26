"""row level security on every table

Supabase can offer the public schema on a web API of its own. The app doesn't use that, but it can
be switched on with a click, and then the grants Supabase gives by default would show every row to
anyone with the project's public key. With row level security and no policy, only the tables' owner
sees rows, and that is who the API connects as.

Every new table needs the same line in the migration that creates it (tests/test_migrations.py).

Revision ID: e7a4c09d1b36
Revises: c3d81f6b2e47
Create Date: 2026-12-25 20:30:00
"""
from alembic import op

revision = 'e7a4c09d1b36'
down_revision = 'c3d81f6b2e47'
branch_labels = None
depends_on = None

TABLES = (
    'alembic_version',
    'artifacts',
    'jobs',
    'observations',
    'plays',
    'stats',
    'tracks',
    'users',
    'videos',
)


def upgrade() -> None:
    for table in TABLES:
        op.execute(f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY')


def downgrade() -> None:
    for table in TABLES:
        op.execute(f'ALTER TABLE {table} DISABLE ROW LEVEL SECURITY')
