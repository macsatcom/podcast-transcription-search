async def test_status_page_has_usage_sections(client):
    r = await client.get("/admin/status")
    assert r.status_code == 200
    for marker in (
        "costsPanel()",
        "healthPanel()",
        "syncAll()",
        "qualityStats",
        "reembed.message",
        "confirmReembed()",
        "/static/js/admin.js",
    ):
        assert marker in r.text, marker


async def test_settings_page_has_no_usage_sections(client):
    r = await client.get("/admin")
    assert r.status_code == 200
    assert "saveModels()" in r.text
    assert 'href="/admin/status"' in r.text
    assert "/static/js/admin.js" in r.text
    for marker in ("costsPanel()", "healthPanel()", "syncAll()", "qualityStats"):
        assert marker not in r.text, marker


async def test_nav_has_settings_and_status(client):
    r = await client.get("/")
    assert 'href="/admin/status"' in r.text
