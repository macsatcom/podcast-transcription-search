"""Episode queue hold

Revision ID: 0015_episode_queue_hold
Revises: 0014_saved_searches
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0015_episode_queue_hold"
down_revision = "0014_saved_searches"
branch_labels = None
depends_on = None

# IF NOT EXISTS: 0001 builds fresh databases from current model metadata.
UPGRADE_SQL = [
    "ALTER TABLE episodes ADD COLUMN IF NOT EXISTS queue_hold_at TIMESTAMPTZ",
]


def upgrade() -> None:
    for stmt in UPGRADE_SQL:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("ALTER TABLE episodes DROP COLUMN IF EXISTS queue_hold_at")
