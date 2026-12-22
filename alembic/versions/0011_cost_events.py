"""Per-stage cost ledger (cost_events) with a one-time legacy backfill

Revision ID: 0011_cost_events
Revises: 0010_episode_cost_at
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0011_cost_events"
down_revision = "0010_episode_cost_at"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # IF NOT EXISTS: 0001 builds fresh databases from current model metadata.
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS cost_events (
            id UUID PRIMARY KEY,
            episode_id UUID REFERENCES episodes(id) ON DELETE SET NULL,
            podcast_id UUID REFERENCES podcasts(id) ON DELETE SET NULL,
            stage TEXT NOT NULL,
            model TEXT,
            amount DOUBLE PRECISION NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_cost_events_created_at ON cost_events (created_at)")
    # One row per already-costed episode; skipped once the ledger has any rows.
    op.execute(
        """
        INSERT INTO cost_events (id, episode_id, podcast_id, stage, model, amount, created_at)
        SELECT gen_random_uuid(), id, podcast_id, 'legacy', model_used, cost,
               COALESCE(cost_at, updated_at, created_at, now())
        FROM episodes
        WHERE cost > 0 AND NOT EXISTS (SELECT 1 FROM cost_events)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS cost_events")
