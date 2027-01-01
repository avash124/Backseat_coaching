"""court mapping: calibrations, saved courts, and jobs that only map the court

Revision ID: a91f3e6d7c20
Revises: e7a4c09d1b36
Create Date: 2026-12-30 12:00:00
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = 'a91f3e6d7c20'
down_revision = 'e7a4c09d1b36'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'saved_courts',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('user_id', sa.UUID(), nullable=False),
        sa.Column('name', sa.String(), nullable=False),
        sa.Column('level', sa.String(), nullable=False),
        sa.Column('length_ft', sa.Float(), nullable=False),
        sa.Column('solution', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_saved_courts_user_id', 'saved_courts', ['user_id'])

    op.create_table(
        'calibrations',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('video_id', sa.UUID(), nullable=False),
        sa.Column('status', sa.String(), nullable=False),
        sa.Column('error', sa.String(), nullable=True),
        sa.Column('clicks', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('saved_court_id', sa.UUID(), nullable=True),
        sa.Column('solution', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('problems', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('preview', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('mapping', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('modal_call_id', sa.String(), nullable=True),
        sa.Column('last_checked_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['video_id'], ['videos.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['saved_court_id'], ['saved_courts.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_calibrations_video_id', 'calibrations', ['video_id'])
    op.create_index('ix_calibrations_saved_court_id', 'calibrations', ['saved_court_id'])

    # The default is for the jobs there are, and for the API version that still runs during a deploy.
    op.add_column('jobs', sa.Column('kind', sa.String(), server_default='analysis', nullable=False))
    op.add_column('jobs', sa.Column('calibration_id', sa.UUID(), nullable=True))
    op.create_foreign_key(
        'jobs_calibration_id_fkey', 'jobs', 'calibrations', ['calibration_id'], ['id'],
        ondelete='SET NULL',
    )
    op.create_index('ix_jobs_calibration_id', 'jobs', ['calibration_id'])

    # As in e7a4c09d1b36.
    op.execute('ALTER TABLE saved_courts ENABLE ROW LEVEL SECURITY')
    op.execute('ALTER TABLE calibrations ENABLE ROW LEVEL SECURITY')


def downgrade() -> None:
    op.drop_column('jobs', 'calibration_id')
    op.drop_column('jobs', 'kind')
    op.drop_table('calibrations')
    op.drop_table('saved_courts')
