"""A role's age label is computed when it is read, not frozen when it was saved."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from job_search_mcp.storage import user_store
from job_search_mcp.utils.posting_age import relative_posted_label

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def _save(user_id: int, posted_at: str | None, stale_label: str = "2 days ago") -> int:
    saved = user_store.save_or_merge_discovered_role_for_user(
        user_id,
        {
            "canonical_url": f"https://example.com/jobs/{posted_at}",
            "company": "Acme",
            "job_title": "Staff Engineer",
            "raw_text": "x" * 50,
            "posted_at": posted_at,
            "posted_label": stale_label,
        },
    )
    return saved["id"]


@pytest.fixture
def user_id() -> int:
    return {"id": user_store.LOCAL_USER_ID}["id"]


def test_list_and_detail_reads_show_the_current_age_not_the_saved_one(user_id):
    posted = (datetime.now(timezone.utc) - timedelta(days=51)).isoformat()
    role_id = _save(user_id, posted, stale_label="2 days ago")

    detail = user_store.get_discovered_role_for_user(user_id, role_id)
    listed = next(r for r in user_store.list_discovered_roles_for_user(user_id, "active") if r["id"] == role_id)

    assert detail["posted_label"] == "51 days ago"
    assert listed["posted_label"] == "51 days ago"


def test_a_row_without_a_parseable_posted_at_keeps_its_stored_label(user_id):
    role_id = _save(user_id, None, stale_label="Date unavailable")
    assert user_store.get_discovered_role_for_user(user_id, role_id)["posted_label"] == "Date unavailable"
    role_id = _save(user_id, "sometime in spring", stale_label="spring")
    assert user_store.get_discovered_role_for_user(user_id, role_id)["posted_label"] == "spring"


def test_the_stored_column_is_left_alone(user_id):
    role_id = _save(user_id, (datetime.now(timezone.utc) - timedelta(days=9)).isoformat(), stale_label="2 days ago")
    conn = user_store.get_db_connection()
    try:
        raw = conn.execute("SELECT posted_label FROM discovered_roles WHERE id = ?", (role_id,)).fetchone()[0]
    finally:
        conn.close()
    assert raw == "2 days ago"


@pytest.mark.parametrize(
    "posted_at, expected",
    [
        ("2026-12-10T09:00:00Z", "3 hours ago"),
        ("2026-12-10T09:00:00", "3 hours ago"),  # naive means UTC
        ("2026-12-10T09:00:00+00:00", "3 hours ago"),
        ("2026-08-05", "127 days ago"),  # date-only means UTC midnight
        ("2026-12-09T12:00:00Z", "1 day ago"),
        ("2026-12-10T10:00:00-05:00", "1 hour ago"),
        ("nonsense", None),
        (None, None),
    ],
)
def test_relative_label_reads_naive_and_date_only_as_utc(posted_at, expected):
    assert relative_posted_label(posted_at, now=NOW) == expected
