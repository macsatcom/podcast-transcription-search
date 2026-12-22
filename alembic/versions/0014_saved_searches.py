"""Saved searches with alerts

Revision ID: 0014_saved_searches
Revises: 0013_drop_legacy_3072_index
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0014_saved_searches"
down_revision = "0013_drop_legacy_3072_index"
branch_labels = None
depends_on = None

# IF NOT EXISTS: 0001 builds fresh databases from current model metadata.
UPGRADE_SQL = [
    """
    CREATE TABLE IF NOT EXISTS saved_searches (
        id UUID PRIMARY KEY,
        query TEXT NOT NULL,
        mode TEXT NOT NULL DEFAULT 'fts',
        podcast_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_notified_episode_ids JSONB NOT NULL DEFAULT '[]'::jsonb
    )
    """,
]


def upgrade() -> None:
    for stmt in UPGRADE_SQL:
        op.execute(stmt)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS saved_searches")
