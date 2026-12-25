"""Repair a collation version mismatch after a postgres image update.

A newer image can ship a newer libc whose text sort order differs from the one
the database was created with. Postgres then warns on every connection, and
indexes on text columns may be ordered by the old rules. Rebuild only the
indexes that depend on a libc collation (never the large vector indexes) and
record the new version, so no manual steps are needed after an upgrade.
"""

import logging

from sqlalchemy import text

from app.database import engine

logger = logging.getLogger(__name__)

_VERSIONS = text(
    "SELECT datname, datcollversion, pg_database_collation_actual_version(oid) "
    "FROM pg_database WHERE datname = current_database()"
)

# Indexes with at least one column using the database default or a libc
# collation (C/POSIX do not depend on libc).
_AFFECTED_INDEXES = text(
    """
    SELECT DISTINCT format('%I.%I', n.nspname, ic.relname)
    FROM pg_index i
    JOIN pg_class ic ON ic.oid = i.indexrelid
    JOIN pg_namespace n ON n.oid = ic.relnamespace
    CROSS JOIN LATERAL unnest(i.indcollation::oid[]) AS coll(oid)
    JOIN pg_collation c ON c.oid = coll.oid
    WHERE c.collprovider IN ('d', 'c')
      AND c.collname NOT IN ('C', 'POSIX', 'ucs_basic')
      AND n.nspname NOT IN ('pg_catalog', 'information_schema')
      AND n.nspname NOT LIKE 'pg_toast%'
    """
)


async def repair_collation_mismatch() -> dict:
    async with engine.connect() as conn:
        name, recorded, actual = (await conn.execute(_VERSIONS)).one()
        if not recorded or not actual or recorded == actual:
            return {"repaired": False, "reindexed": 0}
        indexes = [row[0] for row in await conn.execute(_AFFECTED_INDEXES)]

    logger.warning("Collation version changed (%s -> %s): rebuilding %d text indexes", recorded, actual, len(indexes))
    # REINDEX CONCURRENTLY cannot run inside a transaction block.
    async with engine.connect() as conn:
        conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
        for index in indexes:
            await conn.execute(text(f"REINDEX INDEX CONCURRENTLY {index}"))
        quoted = name.replace('"', '""')
        await conn.execute(text(f'ALTER DATABASE "{quoted}" REFRESH COLLATION VERSION'))
    logger.info("Collation repair done: %d indexes rebuilt, version %s recorded", len(indexes), actual)
    return {"repaired": True, "reindexed": len(indexes)}


async def repair_collation_mismatch_safely() -> None:
    """Startup hook: never let a failed repair take the app down."""
    try:
        await repair_collation_mismatch()
    except Exception:
        logger.exception("Collation repair failed; postgres keeps warning until it succeeds")
