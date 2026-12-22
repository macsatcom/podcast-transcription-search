"""Episode cost_at: when the episode's cost was last written (monthly spend basis)

Revision ID: 0010_episode_cost_at
Revises: 0009_episode_retry
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0010_episode_cost_at"
down_revision = "0009_episode_retry"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # IF NOT EXISTS: 0001 builds fresh databases from current model metadata.
    op.execute("ALTER TABLE episodes ADD COLUMN IF NOT EXISTS cost_at TIMESTAMPTZ")
    # Best available approximation for historical rows.
    op.execute("UPDATE episodes SET cost_at = updated_at WHERE cost IS NOT NULL AND cost_at IS NULL")


def downgrade() -> None:
    op.execute("ALTER TABLE episodes DROP COLUMN IF EXISTS cost_at")
