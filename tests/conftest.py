from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    """Every test gets its own empty data dir: database, saved resume, exports, added companies."""
    monkeypatch.setenv("JOB_SEARCH_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("JOB_SEARCH_EXPORT_DIR", raising=False)
    from job_search_mcp.services.discovery import source_catalog

    source_catalog._CATALOG_CACHE.clear()


@pytest.fixture
def list_role_sightings():
    """Read every sighting row for one role, oldest first (test-only helper)."""
    from job_search_mcp.storage.user_store import get_db_connection

    def _list(role_id: int):
        conn = get_db_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM role_sightings WHERE role_id = ? ORDER BY seen_at ASC, id ASC",
                (role_id,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    return _list
