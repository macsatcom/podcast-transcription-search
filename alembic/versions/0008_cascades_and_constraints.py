"""DB integrity: ON DELETE CASCADE, episode status CHECK, settings.value NOT NULL,
one-off ABS podcast dedup (moved here from app startup)

Revision ID: 0008_cascades_and_constraints
Revises: 0007_source_health
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0008_cascades_and_constraints"
down_revision = "0007_source_health"
branch_labels = None
depends_on = None

# (table, column, referenced table)
CASCADE_FKS = [
    ("episodes", "podcast_id", "podcasts"),
    ("transcripts", "episode_id", "episodes"),
    ("transcript_chunks", "transcript_id", "transcripts"),
    ("source_configs", "podcast_id", "podcasts"),
    ("episode_topics", "episode_id", "episodes"),
    ("episode_topics", "topic_id", "topic_clusters"),
]

# Frozen copy of app.models.episode.EPISODE_STATUSES at this revision.
EPISODE_STATUSES = (
    "new",
    "downloading",
    "transcribing",
    "summarizing",
    "indexing",
    "ready",
    "error",
    "unavailable",
)
STATUS_CHECK = "ck_episodes_status"


def _recreate_fk(table: str, column: str, ref: str, on_delete: str) -> None:
    """Drop whatever FK currently covers table(column) and recreate it.

    Constraint names are looked up in pg_constraint rather than guessed, and the
    original name is reused (falling back to Postgres' default naming).
    """
    op.execute(
        f"""
        DO $$
        DECLARE
            fk_name text;
        BEGIN
            SELECT c.conname INTO fk_name
            FROM pg_constraint c
            JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY (c.conkey)
            WHERE c.contype = 'f'
              AND c.conrelid = '{table}'::regclass
              AND c.confrelid = '{ref}'::regclass
              AND array_length(c.conkey, 1) = 1
              AND a.attname = '{column}'
            LIMIT 1;
            IF fk_name IS NULL THEN
                fk_name := '{table}_{column}_fkey';
            ELSE
                EXECUTE format('ALTER TABLE {table} DROP CONSTRAINT %I', fk_name);
            END IF;
            EXECUTE format(
                'ALTER TABLE {table} ADD CONSTRAINT %I FOREIGN KEY ({column}) REFERENCES {ref}(id) {on_delete}',
                fk_name
            );
        END $$;
        """
    )


def upgrade() -> None:
    allowed = ", ".join(f"'{s}'" for s in EPISODE_STATUSES)

    # Fail loudly (before touching anything) rather than silently rewriting
    # episode statuses we don't recognise.
    op.execute(
        f"""
        DO $$
        DECLARE
            bad text;
        BEGIN
            SELECT string_agg(DISTINCT status, ', ') INTO bad
            FROM episodes WHERE status NOT IN ({allowed});
            IF bad IS NOT NULL THEN
                RAISE EXCEPTION 'Migration 0008: episodes contain unknown status values: %. Map them to one of: {", ".join(EPISODE_STATUSES)}; then re-run.', bad;
            END IF;
        END $$;
        """
    )

    for table, column, ref in CASCADE_FKS:
        _recreate_fk(table, column, ref, "ON DELETE CASCADE")

    op.execute(f"ALTER TABLE episodes DROP CONSTRAINT IF EXISTS {STATUS_CHECK}")
    op.execute(f"ALTER TABLE episodes ADD CONSTRAINT {STATUS_CHECK} CHECK (status IN ({allowed}))")

    op.execute("UPDATE settings SET value = '' WHERE value IS NULL")
    op.execute("ALTER TABLE settings ALTER COLUMN value SET DEFAULT ''")
    op.execute("ALTER TABLE settings ALTER COLUMN value SET NOT NULL")

    # One-off ABS podcast dedup, formerly app.main._deduplicate_abs_podcasts.
    # Same semantics: per duplicated abs_item_id keep the podcast with the most
    # ready episodes (then most episodes); for each loser, delete its episodes
    # whose guid the keeper already had, move the rest plus its source configs
    # to the keeper, then delete the loser. Runs after the cascades above so
    # deleted episodes take their transcripts/chunks/topic links with them.
    op.execute(
        """
        DO $$
        DECLARE
            dup record;
            keep_id uuid;
            loser_id uuid;
            keep_guids text[];
        BEGIN
            IF EXISTS (SELECT 1 FROM settings WHERE key = 'abs_dedup_2025') THEN
                RETURN;
            END IF;

            FOR dup IN
                SELECT abs_item_id FROM podcasts
                WHERE abs_item_id IS NOT NULL
                GROUP BY abs_item_id HAVING count(*) > 1
            LOOP
                SELECT p.id INTO keep_id
                FROM podcasts p
                WHERE p.abs_item_id = dup.abs_item_id
                ORDER BY
                    (SELECT count(*) FROM episodes e WHERE e.podcast_id = p.id AND e.status = 'ready') DESC,
                    (SELECT count(*) FROM episodes e WHERE e.podcast_id = p.id) DESC
                LIMIT 1;

                SELECT coalesce(array_agg(guid), '{}') INTO keep_guids
                FROM episodes WHERE podcast_id = keep_id;

                FOR loser_id IN
                    SELECT id FROM podcasts WHERE abs_item_id = dup.abs_item_id AND id <> keep_id
                LOOP
                    DELETE FROM episodes WHERE podcast_id = loser_id AND guid = ANY (keep_guids);
                    UPDATE episodes SET podcast_id = keep_id WHERE podcast_id = loser_id;
                    UPDATE source_configs SET podcast_id = keep_id WHERE podcast_id = loser_id;
                    DELETE FROM podcasts WHERE id = loser_id;
                END LOOP;
            END LOOP;

            INSERT INTO settings (key, value) VALUES ('abs_dedup_2025', '1');
        END $$;
        """
    )


def downgrade() -> None:
    # The ABS dedup data step is irreversible (merged/deleted rows cannot be
    # restored); only the schema changes are undone here.
    op.execute("ALTER TABLE settings ALTER COLUMN value DROP NOT NULL")
    op.execute("ALTER TABLE settings ALTER COLUMN value DROP DEFAULT")
    op.execute(f"ALTER TABLE episodes DROP CONSTRAINT IF EXISTS {STATUS_CHECK}")
    for table, column, ref in CASCADE_FKS:
        _recreate_fk(table, column, ref, "")
