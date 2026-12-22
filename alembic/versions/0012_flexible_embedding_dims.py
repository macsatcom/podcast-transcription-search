"""Dimension-agnostic embedding columns + 2048-dim HNSW index

transcript_chunks.embedding and topic_clusters.embedding become untyped
``vector`` so 2048-dim (new default) and 3072-dim (legacy) rows can coexist
during a re-embed. Each dimension gets its own partial halfvec HNSW index;
the existing ix_chunks_embedding_3072 (0005) is kept as is.

Operational notes:
- Changing the column type rewrites transcript_chunks and rebuilds the 3072
  HNSW index under an ACCESS EXCLUSIVE lock: search and indexing block until
  it finishes. Run it in a maintenance window, and consider raising
  maintenance_work_mem for the index builds.
- The extension is updated first (best effort) so hnsw.iterative_scan
  (pgvector >= 0.8) is available; the searcher also falls back without it.
- Downgrade fails while any non-3072 transcript_chunks OR topic_clusters
  embeddings exist: re-embed or NULL them first.

Revision ID: 0012_flexible_embedding_dims
Revises: 0011_cost_events
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op

revision = "0012_flexible_embedding_dims"
down_revision = "0011_cost_events"
branch_labels = None
depends_on = None

TABLES = ("transcript_chunks", "topic_clusters")


def upgrade() -> None:
    op.execute(
        """
        DO $$
        BEGIN
            ALTER EXTENSION vector UPDATE;
        EXCEPTION WHEN others THEN
            RAISE NOTICE 'Could not update the vector extension: %', SQLERRM;
        END $$
        """
    )
    # Guarded: 0001 builds fresh databases from current model metadata (already untyped).
    for table in TABLES:
        op.execute(
            f"""
            DO $$
            BEGIN
                IF (SELECT format_type(atttypid, atttypmod) FROM pg_attribute
                    WHERE attrelid = '{table}'::regclass AND attname = 'embedding') <> 'vector' THEN
                    ALTER TABLE {table} ALTER COLUMN embedding TYPE vector;
                END IF;
            END $$
            """
        )
    op.execute("ALTER TABLE transcript_chunks ADD COLUMN IF NOT EXISTS embedding_recipe TEXT")
    op.execute(
        """
        DO $$
        BEGIN
            CREATE INDEX IF NOT EXISTS ix_chunks_embedding_2048
            ON transcript_chunks
            USING hnsw ((embedding::halfvec(2048)) halfvec_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            WHERE embedding_dim = 2048;
        EXCEPTION WHEN others THEN
            RAISE WARNING
                'Could not create 2048 hnsw index on transcript_chunks.embedding: %',
                SQLERRM;
        END $$
        """
    )


def downgrade() -> None:
    # Fails if any non-3072 chunk or topic embeddings exist: re-embed them (or NULL them) first.
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_2048")
    op.execute("ALTER TABLE transcript_chunks DROP COLUMN IF EXISTS embedding_recipe")
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ALTER COLUMN embedding TYPE vector(3072)")
