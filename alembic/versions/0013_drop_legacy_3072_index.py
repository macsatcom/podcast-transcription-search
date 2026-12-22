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

revision = "0013_drop_legacy_3072_index"
down_revision = "0012_flexible_embedding_dims"
branch_labels = None
depends_on = None

# Frozen copies (migrations must not import app code that may change later). A test
# asserts they equal app.services.cutover's runtime constants.
LEGACY_3072_INDEX_SQL = """
DO $$
BEGIN
    CREATE INDEX IF NOT EXISTS ix_chunks_embedding_3072
    ON transcript_chunks
    USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE embedding_dim = 3072;
EXCEPTION WHEN others THEN
    RAISE WARNING 'Could not create 3072 hnsw index on transcript_chunks.embedding: %', SQLERRM;
END $$
"""

DROP_LEGACY_3072_INDEX_SQL = """
DO $$
DECLARE
    dims text := (SELECT NULLIF(btrim(value), '') FROM settings WHERE key = 'embedding_dimensions');
    model text := (SELECT NULLIF(btrim(value), '') FROM settings WHERE key = 'embedding_model');
BEGIN
    IF EXISTS (SELECT 1 FROM transcript_chunks WHERE embedding_dim = 3072)
       OR NOT EXISTS (SELECT 1 FROM transcript_chunks)
       OR dims = '3072'
       OR (dims IS NULL AND COALESCE(model, 'openai/text-embedding-3-large') = 'openai/text-embedding-3-large') THEN
        RAISE NOTICE 'ix_chunks_embedding_3072 still needed (3072 rows, empty table or 3072 config); keeping it';
    ELSE
        DROP INDEX IF EXISTS ix_chunks_embedding_3072;
    END IF;
END $$
"""


def upgrade() -> None:
    op.execute(DROP_LEGACY_3072_INDEX_SQL)


def downgrade() -> None:
    op.execute(LEGACY_3072_INDEX_SQL)
