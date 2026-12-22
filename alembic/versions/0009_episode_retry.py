"""Episode auto-retry bookkeeping: retry_count, next_retry_at

Revision ID: 0009_episode_retry
Revises: 0008_cascades_and_constraints
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0009_episode_retry"
down_revision = "0008_cascades_and_constraints"
branch_labels = None
depends_on = None

# IF NOT EXISTS: 0001 builds fresh databases from current model metadata.
COLUMNS = [
    ("retry_count", "INTEGER NOT NULL DEFAULT 0"),
    ("next_retry_at", "TIMESTAMPTZ"),
]


def upgrade() -> None:
    for name, ddl in COLUMNS:
        op.execute(f"ALTER TABLE episodes ADD COLUMN IF NOT EXISTS {name} {ddl}")


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.execute(f"ALTER TABLE episodes DROP COLUMN IF EXISTS {name}")
