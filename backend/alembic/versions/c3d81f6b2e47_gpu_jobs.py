"""gpu jobs: how to find the running job, and what it reports

Revision ID: c3d81f6b2e47
Revises: 51afcc94478c
Create Date: 2026-12-24 02:10:00
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = 'c3d81f6b2e47'
down_revision = '51afcc94478c'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('jobs', sa.Column('modal_call_id', sa.String(), nullable=True))
    op.add_column('jobs', sa.Column('last_checked_at', sa.DateTime(timezone=True), nullable=True))
    op.add_column('jobs', sa.Column('gpu_seconds', sa.Float(), nullable=True))
    op.add_column('jobs', sa.Column('est_cost_usd', sa.Float(), nullable=True))
    op.add_column('jobs', sa.Column('stage_seconds', postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.alter_column('jobs', 'pipeline_version', existing_type=sa.String(), nullable=True)


def downgrade() -> None:
    op.execute("UPDATE jobs SET pipeline_version = '' WHERE pipeline_version IS NULL")
    op.alter_column('jobs', 'pipeline_version', existing_type=sa.String(), nullable=False)
    op.drop_column('jobs', 'stage_seconds')
    op.drop_column('jobs', 'est_cost_usd')
    op.drop_column('jobs', 'gpu_seconds')
    op.drop_column('jobs', 'last_checked_at')
    op.drop_column('jobs', 'modal_call_id')
