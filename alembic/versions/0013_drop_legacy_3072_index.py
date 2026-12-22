"""Drop the legacy 3072 HNSW index once no 3072-dim chunks remain

Guarded: while any transcript_chunks row still has embedding_dim = 3072 (a
cutover in progress, or 3072 is the chosen final config), or the table is
empty (fresh install, default config 3072), this only raises a NOTICE and
keeps the index. Safe to ship before the cutover finishes; re-run
`upgrade` afterwards, or use the admin "Finish cutover" action (same SQL plus
VACUUM ANALYZE). Downgrade recreates the index exactly as 0005 built it.

Revision ID: 0013_drop_legacy_3072_index
Revises: 0012_flexible_embedding_dims
Create Date: 2026-12-22
"""

from __future__ import annotations

from alembic import op
from app.services.cutover import DROP_LEGACY_3072_INDEX_SQL

revision = "0013_drop_legacy_3072_index"
down_revision = "0012_flexible_embedding_dims"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(DROP_LEGACY_3072_INDEX_SQL)


def downgrade() -> None:
    op.execute(
        """
        DO $$
        BEGIN
            CREATE INDEX IF NOT EXISTS ix_chunks_embedding_3072
            ON transcript_chunks
            USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            WHERE embedding_dim = 3072;
        EXCEPTION WHEN others THEN
            RAISE WARNING
                'Could not create 3072 hnsw index on transcript_chunks.embedding: %',
                SQLERRM;
        END $$
        """
    )
