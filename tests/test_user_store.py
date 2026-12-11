import pytest

from job_search_mcp.storage import user_store


def test_discovered_role_upsert_preserves_dismissed_state():
    user = {"id": user_store.LOCAL_USER_ID}

    saved = user_store.save_or_merge_discovered_role_for_user(
        user["id"],
        {
            "canonical_url": "https://jobs.example.com/role/123",
            "source_urls": ["https://jobs.example.com/role/123?gh_jid=1"],
            "source_domain": "jobs.example.com",
            "company": "Acme",
            "job_title": "Applied AI Engineer",
            "remote_mode": "remote",
            "employment_type": "full_time",
            "posted_label": "2 days ago",
            "archetype": "applied_ai_llmops",
            "extraction_confidence": 0.9,
            "raw_text": "A" * 500,
            "short_tldr": "Build AI systems.",
            "matched_filters": ["remote"],
            "possible_blockers": [],
            "rank_score": 88,
        },
    )

    user_store.update_discovered_role_inbox_state_for_user(user["id"], saved["id"], "dismissed")
    merged = user_store.save_or_merge_discovered_role_for_user(
        user["id"],
        {
            "canonical_url": "https://jobs.example.com/role/123",
            "source_urls": ["https://boards.example.com/job/123"],
            "source_domain": "jobs.example.com",
            "company": "Acme",
            "job_title": "Applied AI Engineer",
            "remote_mode": "remote",
            "employment_type": "full_time",
            "posted_label": "Today",
            "archetype": "applied_ai_llmops",
            "extraction_confidence": 0.92,
            "raw_text": "B" * 500,
            "short_tldr": "Build AI systems faster.",
            "matched_filters": ["remote", "python"],
            "possible_blockers": [],
            "rank_score": 90,
        },
    )

    assert merged["id"] == saved["id"]
    assert merged["inbox_state"] == "dismissed"


def test_discovered_role_feedback_and_listing_order():
    user = {"id": user_store.LOCAL_USER_ID}
    first = user_store.save_or_merge_discovered_role_for_user(
        user["id"],
        {
            "canonical_url": "https://jobs.example.com/role/first",
            "source_urls": ["https://jobs.example.com/role/first"],
            "source_domain": "jobs.example.com",
            "company": "Bravo",
            "job_title": "Platform Engineer",
            "remote_mode": "remote",
            "employment_type": "full_time",
            "posted_at": "2026-04-20T00:00:00+00:00",
            "posted_label": "Today",
            "archetype": "platform_infrastructure",
            "extraction_confidence": 0.9,
            "raw_text": "C" * 500,
            "short_tldr": "Platform work.",
            "rank_score": 95,
        },
    )
    second = user_store.save_or_merge_discovered_role_for_user(
        user["id"],
        {
            "canonical_url": "https://jobs.example.com/role/second",
            "source_urls": ["https://jobs.example.com/role/second"],
            "source_domain": "jobs.example.com",
            "company": "Acme",
            "job_title": "Backend Engineer",
            "remote_mode": "remote",
            "employment_type": "full_time",
            "posted_at": "2026-04-19T00:00:00+00:00",
            "posted_label": "1 day ago",
            "archetype": "software_engineering",
            "extraction_confidence": 0.88,
            "raw_text": "D" * 500,
            "short_tldr": "Backend role.",
            "rank_score": 80,
        },
    )

    user_store.record_discovered_role_feedback_for_user(
        user["id"],
        second["id"],
        "not_relevant",
        ["wrong role family"],
        "Too frontend-heavy",
    )
    user_store.update_discovered_role_inbox_state_for_user(user["id"], second["id"], "dismissed")

    active_roles = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active")
    dismissed_roles = user_store.list_discovered_roles_for_user(user["id"], inbox_state="dismissed")
    feedback = user_store.list_discovered_role_feedback_for_user(user["id"], second["id"], limit=5)

    assert [role["id"] for role in active_roles] == [first["id"]]
    assert dismissed_roles[0]["id"] == second["id"]
    assert feedback[0]["decision"] == "not_relevant"
    assert feedback[0]["reasons"] == ["wrong role family"]


def _seed_discovered_role(user_id: int, url: str, *, title: str = "Applied AI Engineer", rank: float = 80.0):
    return user_store.save_or_merge_discovered_role_for_user(
        user_id,
        {
            "canonical_url": url,
            "source_urls": [url],
            "source_domain": "jobs.example.com",
            "company": "Acme",
            "job_title": title,
            "remote_mode": "remote",
            "employment_type": "full_time",
            "posted_label": "2 days ago",
            "archetype": "applied_ai_llmops",
            "extraction_confidence": 0.9,
            "raw_text": "A" * 500,
            "short_tldr": "Build AI systems.",
            "matched_filters": ["remote"],
            "possible_blockers": [],
            "rank_score": rank,
        },
    )


def test_discovered_role_list_omits_raw_text_but_detail_keeps_it():
    user = {"id": user_store.LOCAL_USER_ID}
    saved = _seed_discovered_role(user["id"], "https://jobs.example.com/role/payload")

    listed = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active")
    detail = user_store.get_discovered_role_for_user(user["id"], saved["id"])

    assert len(listed) == 1
    assert "raw_text" not in listed[0]
    assert listed[0]["short_tldr"] == "Build AI systems."
    assert detail["raw_text"] == "A" * 500


def test_list_discovered_roles_offset_reaches_rows_the_first_page_omitted():
    """Fix 3: `list_discovered_roles_for_user` had a bare `LIMIT` with no
    `OFFSET`, so nothing could ever page past the top `limit` rows -- a
    non-zero `offset` used to be silently ignored (there was no parameter to
    even pass it to). Seeds 5 roles with distinct, known rank scores (the
    default "active" ordering is `rank_score DESC`) and proves a page fetched
    with `offset=2` contains rows the `offset=0` page never returned, in the
    exact rank order expected -- not merely a same-sized, differently
    shuffled result.
    """
    user = {"id": user_store.LOCAL_USER_ID}
    saved = [
        _seed_discovered_role(user["id"], f"https://jobs.example.com/role/offset-{i}", rank=100.0 - i)
        for i in range(5)
    ]

    first_page = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active", limit=2, offset=0)
    second_page = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active", limit=2, offset=2)
    third_page = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active", limit=2, offset=4)

    assert [role["id"] for role in first_page] == [saved[0]["id"], saved[1]["id"]]
    assert [role["id"] for role in second_page] == [saved[2]["id"], saved[3]["id"]]
    assert [role["id"] for role in third_page] == [saved[4]["id"]]

    first_ids = {role["id"] for role in first_page}
    second_ids = {role["id"] for role in second_page}
    assert first_ids.isdisjoint(second_ids), "offset=2 must not repeat rows offset=0 already returned"

    # A default (unspecified) offset is untouched -- every existing caller
    # that never passed one keeps seeing the same top-of-list behaviour.
    default_page = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active", limit=2)
    assert [role["id"] for role in default_page] == [role["id"] for role in first_page]


def test_discovered_role_fit_is_persisted_and_sortable():
    user = {"id": user_store.LOCAL_USER_ID}
    strong = _seed_discovered_role(user["id"], "https://jobs.example.com/role/strong", title="Strong", rank=10.0)
    weak = _seed_discovered_role(user["id"], "https://jobs.example.com/role/weak", title="Weak", rank=99.0)
    _seed_discovered_role(user["id"], "https://jobs.example.com/role/unscored", title="Unscored", rank=95.0)

    user_store.save_discovered_role_fit_for_user(
        user["id"],
        strong["id"],
        {"score": 9, "should_apply": True, "matching_areas": ["python"], "missing_areas": []},
    )
    user_store.save_discovered_role_fit_for_user(
        user["id"],
        weak["id"],
        {"score": 3, "should_apply": False, "matching_areas": [], "missing_areas": ["kubernetes"]},
    )

    detail = user_store.get_discovered_role_for_user(user["id"], strong["id"])
    assert detail["fit_score"] == 9
    assert detail["fit_should_apply"] is True
    assert detail["fit_evaluation"]["matching_areas"] == ["python"]
    assert detail["fit_evaluated_at"]

    by_fit = user_store.list_discovered_roles_for_user(user["id"], inbox_state="active", sort="fit")
    # Scored roles lead, best first; unscored sinks below them despite its higher rank score.
    assert [row["job_title"] for row in by_fit] == ["Strong", "Weak", "Unscored"]
    assert by_fit[0]["fit_should_apply"] is True

    evaluated = user_store.list_discovered_roles_for_user(
        user["id"], inbox_state="active", sort="fit", evaluated_only=True
    )
    assert [row["job_title"] for row in evaluated] == ["Strong", "Weak"]


def test_discovered_role_list_rejects_unknown_sort():
    user = {"id": user_store.LOCAL_USER_ID}

    with pytest.raises(ValueError):
        user_store.list_discovered_roles_for_user(user["id"], sort="nonsense")

