"""Source health columns for the unified sync service

Revision ID: 0007_source_health
Revises: 0006_stored_tsvector
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0007_source_health"
down_revision = "0006_stored_tsvector"
branch_labels = None
depends_on = None

COLUMNS = [
    ("last_success_at", "TIMESTAMPTZ"),
    ("last_error", "TEXT"),
    ("last_error_at", "TIMESTAMPTZ"),
    ("consecutive_failures", "INTEGER NOT NULL DEFAULT 0"),
    ("next_retry_at", "TIMESTAMPTZ"),
    ("poll_interval_minutes", "INTEGER NOT NULL DEFAULT 360"),
    ("last_result_new", "INTEGER NOT NULL DEFAULT 0"),
    ("last_result_skipped", "INTEGER NOT NULL DEFAULT 0"),
]


def upgrade() -> None:
    for name, ddl in COLUMNS:
        op.execute(f"ALTER TABLE source_configs ADD COLUMN IF NOT EXISTS {name} {ddl}")


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.execute(f"ALTER TABLE source_configs DROP COLUMN IF EXISTS {name}")
