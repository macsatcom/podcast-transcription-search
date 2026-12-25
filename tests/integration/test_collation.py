from sqlalchemy import text

from app.services import collation

VERSIONS = text(
    "SELECT datcollversion, pg_database_collation_actual_version(oid) FROM pg_database WHERE datname = current_database()"
)


async def test_repairs_collation_version_mismatch(test_engine):
    # Simulate a database created under an older libc (a postgres image update).
    async with test_engine.begin() as conn:
        await conn.execute(text("UPDATE pg_database SET datcollversion = '0.1' WHERE datname = current_database()"))

    result = await collation.repair_collation_mismatch()

    async with test_engine.connect() as conn:
        recorded, actual = (await conn.execute(VERSIONS)).one()
    assert recorded == actual
    assert result["repaired"] is True
    assert result["reindexed"] > 0  # text indexes (e.g. podcasts/episodes) were rebuilt


async def test_noop_when_versions_match(test_engine):
    await collation.repair_collation_mismatch()  # make sure they match first

    result = await collation.repair_collation_mismatch()

    assert result == {"repaired": False, "reindexed": 0}
