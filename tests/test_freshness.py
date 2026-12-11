from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from job_search_mcp.services.discovery import freshness
from job_search_mcp.services.discovery.freshness import (
    DEFAULT_GAP_DAYS,
    body_drift,
    board_duplicates,
    compute_freshness_for_roles,
    compute_role_freshness,
    days_since_first_sighting,
    normalize_title,
    repost_count,
    resurrections,
    summarize,
)
from job_search_mcp.storage import user_store

# Verdict-shaped names that must never appear as a key anywhere in this
# module's output. This is the structural enforcement of "do not emit a
# verdict" -- see freshness.py's module docstring.
_VERDICT_DENYLIST = ("is_ghost", "ghost", "suspicious", "legitimate", "fake", "verdict", "score")


def _collect_keys(obj, keys: set[str]) -> None:
    """Recursively collect every dict key reachable from `obj`."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.add(str(key))
            _collect_keys(value, keys)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_keys(item, keys)


def _assert_no_verdict_keys(*objs) -> set[str]:
    keys: set[str] = set()
    for obj in objs:
        _collect_keys(obj, keys)
    offenders = [key for key in keys if any(bad in key.lower() for bad in _VERDICT_DENYLIST)]
    assert offenders == [], f"verdict-shaped key(s) found: {offenders}"
    return keys


def _sighting(seen_at: str, *, req_id: str | None = None, body_hash: str | None = None, source: str = "ats_api", id_: int = 0):
    return {"id": id_, "role_id": 1, "seen_at": seen_at, "source": source, "body_hash": body_hash, "req_id": req_id}


def _iso(dt: datetime) -> str:
    return dt.isoformat()


# ---------------------------------------------------------------------------
# days_since_first_sighting -- the sighting history must win over posted_at.
# ---------------------------------------------------------------------------


def test_age_comes_from_sighting_history_not_posted_at():
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    # Ten consecutive daily sightings, oldest one exactly 10 days before "now".
    sightings = [
        _sighting(_iso(now - timedelta(days=10 - i)), id_=i, req_id="R1", body_hash="h1")
        for i in range(10)
    ]
    # The role's ATS-reported posted_at disagrees on purpose: it claims the
    # posting is only one day old, as a board that bumps posted_at on every
    # repost would.
    role = {
        "id": 1,
        "company": "Acme",
        "job_title": "Staff Backend Engineer",
        "posted_at": _iso(now - timedelta(days=1)),
    }

    age = days_since_first_sighting(sightings, now=now)

    assert age == 10
    # The sighting-based age must not match a posted_at-derived age of 1 day --
    # that mismatch is exactly the case this function exists to catch.
    posted_at_age = (now - datetime.fromisoformat(role["posted_at"])).days
    assert posted_at_age == 1
    assert age != posted_at_age

    evidence = compute_role_freshness(role, sightings, now=now)
    assert evidence["days_since_first_sighting"] == 10
    assert "posted 1 day" not in evidence["summary"]
    assert "first seen 10 days ago" in evidence["summary"]


def test_age_is_none_with_no_sightings():
    assert days_since_first_sighting([], now=datetime.now(timezone.utc)) is None


def test_age_floors_at_zero_for_a_sighting_recorded_after_now():
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    sightings = [_sighting(_iso(now + timedelta(days=3)))]
    assert days_since_first_sighting(sightings, now=now) == 0


# ---------------------------------------------------------------------------
# repost_count
# ---------------------------------------------------------------------------


def test_repost_count_one_when_req_id_changes_title_and_company_hold():
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    sightings = [
        _sighting(_iso(now - timedelta(days=5)), id_=1, req_id="R100"),
        _sighting(_iso(now - timedelta(days=3)), id_=2, req_id="R100"),
        _sighting(_iso(now - timedelta(days=1)), id_=3, req_id="R200"),
    ]

    assert repost_count(sightings) == 1


def test_repost_count_zero_when_req_id_never_changes():
    sightings = [_sighting("2026-09-01T00:00:00+00:00", req_id="R1", id_=1), _sighting("2026-09-02T00:00:00+00:00", req_id="R1", id_=2)]
    assert repost_count(sightings) == 0


def test_repost_count_ignores_missing_req_ids():
    sightings = [
        _sighting("2026-09-01T00:00:00+00:00", req_id=None, id_=1),
        _sighting("2026-09-02T00:00:00+00:00", req_id="R1", id_=2),
        _sighting("2026-09-03T00:00:00+00:00", req_id=None, id_=3),
    ]
    assert repost_count(sightings) == 0


def test_repost_count_collapses_flicker_before_counting():
    # A, A, B, B, A -- one real transition A->B, one real transition B->A: two
    # reposts, not four, once repeated polls of the same req id collapse.
    ids = ["A", "A", "B", "B", "A"]
    sightings = [_sighting(f"2026-09-0{i+1}T00:00:00+00:00", req_id=rid, id_=i) for i, rid in enumerate(ids)]
    assert repost_count(sightings) == 2


def test_repost_count_is_order_independent_of_input_order():
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    ordered = [
        _sighting(_iso(now - timedelta(days=5)), id_=1, req_id="R100"),
        _sighting(_iso(now - timedelta(days=3)), id_=2, req_id="R100"),
        _sighting(_iso(now - timedelta(days=1)), id_=3, req_id="R200"),
    ]
    shuffled = [ordered[2], ordered[0], ordered[1]]
    assert repost_count(shuffled) == repost_count(ordered) == 1


# ---------------------------------------------------------------------------
# resurrections
# ---------------------------------------------------------------------------


def test_resurrection_recorded_for_a_gap_wider_than_threshold():
    sightings = [
        _sighting("2026-08-01T00:00:00+00:00", id_=1),
        _sighting("2026-08-02T00:00:00+00:00", id_=2),
        # 20-day silence, well past DEFAULT_GAP_DAYS.
        _sighting("2026-08-22T00:00:00+00:00", id_=3),
    ]

    gaps = resurrections(sightings, gap_days=DEFAULT_GAP_DAYS)

    assert len(gaps) == 1
    assert gaps[0]["gap_days"] == 20
    assert gaps[0]["gap_start"].startswith("2026-08-02")
    assert gaps[0]["gap_end"].startswith("2026-08-22")


def test_no_resurrection_for_ordinary_sweep_to_sweep_gaps():
    sightings = [
        _sighting("2026-08-01T00:00:00+00:00", id_=1),
        _sighting("2026-08-03T00:00:00+00:00", id_=2),
        _sighting("2026-08-05T00:00:00+00:00", id_=3),
    ]
    assert resurrections(sightings, gap_days=DEFAULT_GAP_DAYS) == []


def test_resurrection_threshold_is_configurable():
    sightings = [
        _sighting("2026-08-01T00:00:00+00:00", id_=1),
        _sighting("2026-08-04T00:00:00+00:00", id_=2),
    ]
    assert resurrections(sightings, gap_days=5) == []
    assert len(resurrections(sightings, gap_days=1)) == 1


# ---------------------------------------------------------------------------
# body_drift
# ---------------------------------------------------------------------------


def test_body_drift_true_when_hash_changes_within_same_req_id():
    sightings = [
        _sighting("2026-08-01T00:00:00+00:00", req_id="R1", body_hash="h1", id_=1),
        _sighting("2026-08-05T00:00:00+00:00", req_id="R1", body_hash="h2", id_=2),
    ]

    result = body_drift(sightings)

    assert result["changed"] is True
    assert len(result["events"]) == 1
    assert result["events"][0]["from_hash"] == "h1"
    assert result["events"][0]["to_hash"] == "h2"


def test_body_drift_false_when_hash_change_accompanies_a_repost():
    # Different req_id per hash -- this is a repost, not drift, per the
    # module's stated rule: drift is a hash change *within* one req id.
    sightings = [
        _sighting("2026-08-01T00:00:00+00:00", req_id="R1", body_hash="h1", id_=1),
        _sighting("2026-08-05T00:00:00+00:00", req_id="R2", body_hash="h2", id_=2),
    ]

    result = body_drift(sightings)

    assert result["changed"] is False
    assert result["events"] == []


def test_body_drift_false_when_hash_is_stable():
    sightings = [
        _sighting("2026-08-01T00:00:00+00:00", req_id="R1", body_hash="h1", id_=1),
        _sighting("2026-08-05T00:00:00+00:00", req_id="R1", body_hash="h1", id_=2),
    ]
    assert body_drift(sightings)["changed"] is False


def test_body_drift_is_a_boolean_observation_not_a_key_the_denylist_bans():
    # body_drift is explicitly permitted to be a boolean -- it observes that
    # the text changed, it does not judge what that means. Confirm the key
    # itself passes the denylist scan (it does not contain any banned
    # substring) while still carrying a real bool value.
    result = body_drift([_sighting("2026-08-01T00:00:00+00:00", req_id="R1", body_hash="h1")])
    assert isinstance(result["changed"], bool)
    _assert_no_verdict_keys(result)


# ---------------------------------------------------------------------------
# board_duplicates
# ---------------------------------------------------------------------------


def test_board_duplicates_matches_near_identical_titles_same_company():
    role = {"id": 1, "company": "Acme", "job_title": "Staff Backend Engineer"}
    others = [
        {"id": 2, "company": "Acme", "job_title": "Staff Backend Engineer II"},  # near-identical
        {"id": 3, "company": "Acme", "job_title": "Staff Backend Engineer (Remote)"},  # near-identical
        {"id": 4, "company": "Acme", "job_title": "Frontend Engineer"},  # different role
        {"id": 5, "company": "Other Co", "job_title": "Staff Backend Engineer"},  # different company
        {"id": 6, "company": "Acme", "job_title": "Staff Backend Engineer II", "is_open": False},  # closed
        {"id": 1, "company": "Acme", "job_title": "Staff Backend Engineer"},  # itself
    ]

    result = board_duplicates(role, others)

    assert result["count"] == 2
    matched_ids = {match["role_id"] for match in result["matches"]}
    assert matched_ids == {2, 3}


def test_board_duplicates_zero_with_no_context():
    role = {"id": 1, "company": "Acme", "job_title": "Staff Backend Engineer"}
    assert board_duplicates(role, [])["count"] == 0


def test_normalize_title_strips_parens_and_punctuation():
    assert normalize_title("Staff Backend Engineer (Remote, US)") == "staff backend engineer"
    assert normalize_title("  Staff   Backend-Engineer! ") == "staff backend engineer"


# ---------------------------------------------------------------------------
# summarize -- exact formatting, including the empty-evidence case.
# ---------------------------------------------------------------------------


def test_summary_line_matches_the_documented_format():
    evidence = {
        "days_since_first_sighting": 94,
        "repost_count": 2,
        "resurrection_count": 0,
        "board_duplicates": 7,
        "body_drift": False,
    }
    assert summarize(evidence) == "first seen 94 days ago · reposted 2× · 7 near-identical reqs"


def test_summary_line_with_only_age():
    evidence = {"days_since_first_sighting": 3, "repost_count": 0, "resurrection_count": 0, "board_duplicates": 0, "body_drift": False}
    assert summarize(evidence) == "first seen 3 days ago"


def test_summary_line_singular_day_and_single_duplicate():
    evidence = {"days_since_first_sighting": 1, "repost_count": 0, "resurrection_count": 0, "board_duplicates": 1, "body_drift": False}
    assert summarize(evidence) == "first seen 1 day ago · 1 near-identical req"


def test_summary_line_includes_resurrection_and_drift():
    evidence = {
        "days_since_first_sighting": 40,
        "repost_count": 0,
        "resurrection_count": 1,
        "board_duplicates": 0,
        "body_drift": True,
    }
    assert summarize(evidence) == "first seen 40 days ago · resurrected 1× · body changed without a new posting date"


def test_summary_line_unknown_age():
    evidence = {"days_since_first_sighting": None, "repost_count": 0, "resurrection_count": 0, "board_duplicates": 0, "body_drift": False}
    assert summarize(evidence) == "age unknown"


# ---------------------------------------------------------------------------
# compute_role_freshness -- the composed entry point.
# ---------------------------------------------------------------------------


def test_compute_role_freshness_assembles_every_field():
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    sightings = [
        _sighting(_iso(now - timedelta(days=94)), id_=1, req_id="R1", body_hash="h1"),
        _sighting(_iso(now - timedelta(days=92)), id_=2, req_id="R1", body_hash="h1"),
        _sighting(_iso(now - timedelta(days=90)), id_=3, req_id="R2", body_hash="h2"),
    ]
    role = {"id": 1, "company": "Acme", "job_title": "Staff Backend Engineer"}
    others = [{"id": 2, "company": "Acme", "job_title": "Staff Backend Engineer II"}]

    evidence = compute_role_freshness(role, sightings, other_open_roles=others, now=now)

    assert evidence["days_since_first_sighting"] == 94
    assert evidence["sighting_count"] == 3
    assert evidence["repost_count"] == 1
    assert evidence["board_duplicates"] == 1
    assert evidence["resurrection_count"] == 0
    assert evidence["body_drift"] is False
    assert evidence["summary"] == "first seen 94 days ago · reposted 1× · 1 near-identical req"


# ---------------------------------------------------------------------------
# No verdict, anywhere -- the structural test.
# ---------------------------------------------------------------------------


def test_no_function_returns_a_verdict_shaped_key():
    """No output of any public function in freshness.py carries a verdict-shaped key.

    This is deliberately structural, not a spot check: it collects every dict
    key reachable (recursively, so nested lists of matches/events are covered
    too) from a representative call to each public function, using a scenario
    rich enough to populate every field, and asserts none of those keys
    contain a denylisted substring. `body_drift` is exempted by design -- it
    is an observation, not a judgement -- and is checked separately above to
    confirm it is still a real boolean rather than something that quietly
    stopped being computed.
    """
    now = datetime(2026, 9, 5, tzinfo=timezone.utc)
    sightings = [
        _sighting(_iso(now - timedelta(days=94)), id_=1, req_id="R1", body_hash="h1"),
        _sighting(_iso(now - timedelta(days=60)), id_=2, req_id="R1", body_hash="h2"),
        _sighting(_iso(now - timedelta(days=40)), id_=3, req_id="R2", body_hash="h2"),
        _sighting(_iso(now - timedelta(days=1)), id_=4, req_id="R2", body_hash="h2"),
    ]
    role = {"id": 1, "company": "Acme", "job_title": "Staff Backend Engineer"}
    others = [
        {"id": 2, "company": "Acme", "job_title": "Staff Backend Engineer II"},
        {"id": 3, "company": "Acme", "job_title": "Staff Backend Engineer (Remote)"},
    ]

    evidence = compute_role_freshness(role, sightings, other_open_roles=others, now=now)

    keys = _assert_no_verdict_keys(
        evidence,
        resurrections(sightings),
        body_drift(sightings),
        board_duplicates(role, others),
    )
    # Sanity: the scan actually saw something, so an empty-input false pass
    # isn't masquerading as a real assertion.
    assert "repost_count" in keys
    assert "board_duplicates" in keys
    assert "body_drift" in keys


def test_module_source_has_no_verdict_field_names():
    """Belt and braces: no verdict-shaped identifier appears in the module's own source.

    Catches a verdict field added to a code path this test's scenarios don't
    happen to exercise (e.g. a new branch that only returns the field for
    unusual input), which the runtime key-scan above cannot see if nothing
    calls it.
    """
    import inspect

    source = inspect.getsource(freshness).lower()
    # Checked as quoted string/dict-key literals, not bare substrings -- the
    # module's own docstring discusses these names in prose (in backticks) to
    # explain why they must never appear as real fields, and that discussion
    # is exactly what this test must not flag.
    banned_terms = ("is_ghost", "ghost", "suspicious", "legitimate", "fake", "verdict", "score")
    for term in banned_terms:
        for quoted in (f'"{term}"', f"'{term}'"):
            assert quoted not in source, f"found banned identifier as a literal: {quoted!r}"


# ---------------------------------------------------------------------------
# compute_freshness_for_roles -- the batch wrapper, against a real (test) DB.
# ---------------------------------------------------------------------------


def _make_role(user_id: int, *, canonical_url: str, company: str, job_title: str) -> dict:
    return user_store.save_or_merge_discovered_role_for_user(
        user_id,
        {
            "canonical_url": canonical_url,
            "source_urls": [canonical_url],
            "source_domain": "jobs.example.com",
            "company": company,
            "job_title": job_title,
            "location": "Remote (US)",
            "remote_mode": "remote",
            "employment_type": "full_time",
            "apply_url": f"{canonical_url}/apply",
            "posted_label": "just now",
            "archetype": "software_engineering",
            "extraction_confidence": 0.9,
            "raw_text": f"{job_title} at {company}. " * 5,
            "short_tldr": "Build things.",
            "matched_filters": [],
            "possible_blockers": [],
            "compensation": None,
            "rank_score": 50,
        },
    )


def test_compute_freshness_for_roles_batches_sightings_and_cross_references_board():
    user = {"id": user_store.LOCAL_USER_ID}
    role_a = _make_role(user["id"], canonical_url="https://jobs.example.com/a", company="Acme", job_title="Staff Backend Engineer")
    role_b = _make_role(user["id"], canonical_url="https://jobs.example.com/b", company="Acme", job_title="Staff Backend Engineer II")
    role_c = _make_role(user["id"], canonical_url="https://jobs.example.com/c", company="Other Co", job_title="Frontend Engineer")

    now = datetime.now(timezone.utc)
    user_store.record_role_sighting(role_a["id"], "ats_api", body_hash="h1", req_id="R1", seen_at=_iso(now - timedelta(days=10)))
    user_store.record_role_sighting(role_a["id"], "ats_api", body_hash="h1", req_id="R2", seen_at=_iso(now - timedelta(days=1)))
    user_store.record_role_sighting(role_b["id"], "ats_api", body_hash="h1", req_id="R9", seen_at=_iso(now - timedelta(days=2)))

    results = compute_freshness_for_roles([role_a, role_b, role_c], now=now)

    assert set(results.keys()) == {role_a["id"], role_b["id"], role_c["id"]}
    assert results[role_a["id"]]["days_since_first_sighting"] == 10
    assert results[role_a["id"]]["repost_count"] == 1
    # role_a and role_b are near-identical titles at the same company; role_c
    # is a different company entirely and must not be counted.
    assert results[role_a["id"]]["board_duplicates"] == 1
    assert results[role_b["id"]]["board_duplicates"] == 1
    assert results[role_c["id"]]["board_duplicates"] == 0
    # role_c has no recorded sightings at all.
    assert results[role_c["id"]]["sighting_count"] == 0
    assert results[role_c["id"]]["days_since_first_sighting"] is None

    # set_role_freshness (existing accessor) accepts this shape without error.
    for role_id, evidence in results.items():
        user_store.set_role_freshness(role_id, evidence)
    stored = user_store.get_discovered_role_for_user(user["id"], role_a["id"])
    assert json.loads(stored["freshness_json"])["repost_count"] == 1


def test_compute_freshness_for_roles_empty_input():
    assert compute_freshness_for_roles([]) == {}


def test_summary_line_age_zero_reads_first_seen_today():
    evidence = {"days_since_first_sighting": 0, "repost_count": 0, "resurrection_count": 0, "board_duplicates": 0, "body_drift": False}
    assert summarize(evidence) == "first seen today"
