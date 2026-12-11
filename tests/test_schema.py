"""Storage layer: briefs, companies and their evidence, sightings, triage, freshness and pipeline runs."""

import uuid

import pytest

from job_search_mcp.storage import user_store


def _make_user(suffix: str):
    return {"id": user_store.LOCAL_USER_ID}


def _uniq(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Schema init / migration
# ---------------------------------------------------------------------------


def test_schema_init_is_idempotent():
    conn1 = user_store.get_db_connection()
    conn1.close()
    conn2 = user_store.get_db_connection()
    conn2.close()

    conn = user_store.get_db_connection()
    try:
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                ("briefs",),
            ).fetchall()
        ]
        assert tables == ["briefs"]
    finally:
        conn.close()


def test_fresh_db_has_all_four_new_discovered_roles_columns():
    conn = user_store.get_db_connection()
    try:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(discovered_roles)").fetchall()}
    finally:
        conn.close()
    for expected in ("triage_verdict", "triage_reason", "triage_quote", "brief_version", "freshness_json"):
        assert expected in columns


# ---------------------------------------------------------------------------
# Briefs
# ---------------------------------------------------------------------------


def test_save_brief_versions_monotonically_and_accept_stamps():
    user = _make_user("brief-versions")

    v1 = user_store.save_brief(user["id"], "role_families: [backend]\n")
    assert v1["version"] == 1
    assert v1["accepted_at"] is None
    assert v1["derived_criteria"] == {}

    v2 = user_store.save_brief(user["id"], "role_families: [backend, platform]\n")
    assert v2["version"] == 2

    accepted = user_store.accept_brief(user["id"], 2)
    assert accepted["accepted_at"] is not None

    active = user_store.get_active_brief(user["id"])
    assert active is not None
    assert active["version"] == 2

    # Version 1 remains readable and byte-identical after a second save_brief call.
    still_v1 = user_store.get_brief_version(user["id"], 1)
    assert still_v1["body_yaml"] == v1["body_yaml"]
    assert still_v1["version"] == 1
    assert still_v1["accepted_at"] is None


def test_get_active_brief_returns_none_when_nothing_accepted():
    user = _make_user("brief-no-active")
    user_store.save_brief(user["id"], "role_families: [backend]\n")

    assert user_store.get_active_brief(user["id"]) is None


def test_list_brief_versions_is_newest_first():
    user = _make_user("brief-list")
    user_store.save_brief(user["id"], "v1\n")
    user_store.save_brief(user["id"], "v2\n")
    user_store.save_brief(user["id"], "v3\n")

    versions = user_store.list_brief_versions(user["id"])
    assert [row["version"] for row in versions] == [3, 2, 1]


def test_accept_brief_unknown_version_raises():
    user = _make_user("brief-accept-unknown")
    with pytest.raises(ValueError):
        user_store.accept_brief(user["id"], 99)


def test_set_brief_criteria_on_accepted_version_raises():
    user = _make_user("brief-criteria-immutable")
    user_store.save_brief(user["id"], "role_families: [backend]\n")
    user_store.accept_brief(user["id"], 1)

    with pytest.raises(ValueError):
        user_store.set_brief_criteria(user["id"], 1, {"role_families": ["backend"]})


def test_set_brief_criteria_on_unaccepted_version_succeeds():
    user = _make_user("brief-criteria-ok")
    user_store.save_brief(user["id"], "role_families: [backend]\n")

    updated = user_store.set_brief_criteria(user["id"], 1, {"role_families": ["backend"]})
    assert updated["derived_criteria"] == {"role_families": ["backend"]}

    reloaded = user_store.get_brief_version(user["id"], 1)
    assert reloaded["derived_criteria"] == {"role_families": ["backend"]}


def test_brief_proposal_round_trip_and_invalid_status():
    user = _make_user("brief-proposal")
    brief = user_store.save_brief(user["id"], "role_families: [backend]\n")

    proposal = user_store.create_brief_proposal(
        user["id"],
        brief["id"],
        diff_yaml="exclude_locations: [Onsite]\n",
        rationale="Three dismissals cited onsite-only.",
        evidence=[{"role": "Acme — Backend Engineer", "reason": "onsite only"}],
    )
    assert proposal["status"] == "proposed"
    assert proposal["decided_at"] is None
    assert proposal["evidence"][0]["reason"] == "onsite only"

    proposals = user_store.list_brief_proposals(user["id"], status="proposed")
    assert any(p["id"] == proposal["id"] for p in proposals)

    decided = user_store.decide_brief_proposal(proposal["id"], "accepted")
    assert decided["status"] == "accepted"
    assert decided["decided_at"] is not None

    with pytest.raises(ValueError):
        user_store.decide_brief_proposal(proposal["id"], "maybe")


# ---------------------------------------------------------------------------
# Companies and company evidence
# ---------------------------------------------------------------------------


def test_upsert_company_twice_leaves_one_row():
    name = _uniq("Datadog")
    first = user_store.upsert_company(name, provider="greenhouse", added_by="session")
    second = user_store.upsert_company(name, provider="greenhouse", added_by="session")

    assert first["id"] == second["id"]

    matches = [c for c in user_store.list_companies() if c["name"] == name]
    assert len(matches) == 1


def test_upsert_company_partial_update_does_not_null_out_fields():
    name = _uniq("PartialCo")
    user_store.upsert_company(
        name,
        provider="ashby",
        careers_url="https://partialco.example/careers",
        tags=["fintech"],
        added_by="catalog",
    )

    updated = user_store.upsert_company(name, sponsorship_policy="sponsors", added_by="catalog")

    assert updated["provider"] == "ashby"
    assert updated["careers_url"] == "https://partialco.example/careers"
    assert updated["tags"] == ["fintech"]
    assert updated["sponsorship_policy"] == "sponsors"


def test_upsert_company_never_downgrades_added_by():
    name = _uniq("SessionCo")
    user_store.upsert_company(name, added_by="session")
    reseeded = user_store.upsert_company(name, provider="lever", added_by="catalog")

    assert reseeded["added_by"] == "session"
    assert reseeded["provider"] == "lever"


def test_get_company_is_case_insensitive():
    name = _uniq("CaseCo")
    user_store.upsert_company(name)

    found = user_store.get_company(name.upper())
    assert found is not None
    assert found["name"] == name


def test_list_companies_filters_by_enabled_and_added_by():
    name_a = _uniq("EnabledCo")
    name_b = _uniq("DisabledCo")
    user_store.upsert_company(name_a, added_by="session", enabled=True)
    user_store.upsert_company(name_b, added_by="script", enabled=False)

    enabled_only = {c["name"] for c in user_store.list_companies(enabled=True) if c["name"] in {name_a, name_b}}
    assert enabled_only == {name_a}

    session_only = {c["name"] for c in user_store.list_companies(added_by="session") if c["name"] in {name_a, name_b}}
    assert session_only == {name_a}


def test_list_company_evidence_marks_old_row_stale_but_returns_it():
    name = _uniq("EvidenceCo")
    company = user_store.upsert_company(name)

    old_captured_at = "2026-02-16T00:00:00+00:00"  # ~200 days before 2026-09-05
    user_store.record_company_evidence(
        company["id"],
        question="Do they sponsor visas?",
        answer="Yes, per careers FAQ.",
        source_url="https://evidenceco.example/careers/faq",
        quote="We sponsor H-1B visas.",
        confidence=0.8,
        captured_at=old_captured_at,
    )
    fresh_captured_at = user_store._utcnow()
    user_store.record_company_evidence(
        company["id"],
        question="Do they sponsor visas?",
        answer="Yes, per careers FAQ.",
        source_url="https://evidenceco.example/careers/faq",
        confidence=0.9,
        captured_at=fresh_captured_at,
    )

    rows = user_store.list_company_evidence(company["id"], stale_after_days=180)
    assert len(rows) == 2
    stale_flags = {row["captured_at"]: row["stale"] for row in rows}
    assert stale_flags[old_captured_at] is True
    assert stale_flags[fresh_captured_at] is False


def test_list_company_evidence_treats_unparseable_captured_at_as_stale():
    # An unparseable timestamp is not evidence of freshness -- it must read as
    # stale, not sneak past the staleness check as newer than a dated row.
    name = _uniq("GarbageDateCo")
    company = user_store.upsert_company(name)

    user_store.record_company_evidence(
        company["id"],
        question="Interview format?",
        answer="Unknown",
        source_url="https://garbagedateco.example/careers",
        captured_at="not-a-real-timestamp",
    )

    rows = user_store.list_company_evidence(company["id"])
    assert len(rows) == 1
    assert rows[0]["stale"] is True


def test_list_company_evidence_filters_by_question():
    name = _uniq("QCo")
    company = user_store.upsert_company(name)
    user_store.record_company_evidence(
        company["id"], question="Interview format?", answer="4 rounds", source_url="https://qco.example/a"
    )
    user_store.record_company_evidence(
        company["id"], question="Remote policy?", answer="Hybrid", source_url="https://qco.example/b"
    )

    filtered = user_store.list_company_evidence(company["id"], question="Interview format?")
    assert len(filtered) == 1
    assert filtered[0]["answer"] == "4 rounds"


def test_fresh_db_has_company_evidence_kind_column():
    conn = user_store.get_db_connection()
    try:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(company_evidence)").fetchall()}
    finally:
        conn.close()
    assert "kind" in columns


def test_record_company_evidence_rejects_an_unknown_kind():
    name = _uniq("BadKindCo")
    company = user_store.upsert_company(name)

    with pytest.raises(ValueError):
        user_store.record_company_evidence(
            company["id"],
            question="Do they sponsor visas?",
            answer="Yes",
            source_url="https://badkindco.example/faq",
            kind="maybe",
        )


def test_record_company_evidence_round_trips_an_answer_that_legitimately_starts_with_a_kind_looking_prefix():
    # The exact case the old "[kind] answer" text-prefix encoding would have
    # corrupted: an answer that itself legitimately begins with "[stated] ".
    # `kind` now lives in its own column, so the answer text must come back
    # byte-identical, and `kind` must come back as what was actually passed
    # (here "inferred", deliberately mismatched from the leading text, to
    # prove the two no longer interact at all).
    name = _uniq("PrefixCo")
    company = user_store.upsert_company(name)

    adversarial_answer = "[stated] We infer this from job posting patterns, not a direct statement."
    user_store.record_company_evidence(
        company["id"],
        question="Do they sponsor visas?",
        answer=adversarial_answer,
        source_url="https://prefixco.example/careers",
        kind="inferred",
        quote="some quote",
        confidence=0.4,
    )

    rows = user_store.list_company_evidence(company["id"])
    assert len(rows) == 1
    assert rows[0]["answer"] == adversarial_answer
    assert rows[0]["kind"] == "inferred"


# ---------------------------------------------------------------------------
# Role sightings
# ---------------------------------------------------------------------------


def _make_role(user_id: int, url: str) -> dict:
    return user_store.save_or_merge_discovered_role_for_user(
        user_id,
        {
            "canonical_url": url,
            "source_domain": "boards.example.com",
            "company": "Acme",
            "job_title": "Backend Engineer",
        },
    )


def test_record_and_list_role_sightings_ordering():
    user = _make_user("sightings")
    role = _make_role(user["id"], _uniq("https://boards.example.com/job"))

    user_store.record_role_sighting(role["id"], "ats_sweep", seen_at="2026-01-01T00:00:00+00:00", req_id="req-1")
    user_store.record_role_sighting(role["id"], "ats_sweep", seen_at="2026-01-03T00:00:00+00:00", req_id="req-1")
    user_store.record_role_sighting(role["id"], "ats_sweep", seen_at="2026-01-02T00:00:00+00:00", req_id="req-1")

    sightings = user_store.list_sightings_for_roles([role["id"]])[role["id"]]
    assert [s["seen_at"] for s in sightings] == [
        "2026-01-01T00:00:00+00:00",
        "2026-01-02T00:00:00+00:00",
        "2026-01-03T00:00:00+00:00",
    ]


def test_list_sightings_for_roles_batches_correctly():
    user = _make_user("sightings-batch")
    role_a = _make_role(user["id"], _uniq("https://boards.example.com/job-a"))
    role_b = _make_role(user["id"], _uniq("https://boards.example.com/job-b"))
    role_c = _make_role(user["id"], _uniq("https://boards.example.com/job-c"))  # no sightings

    user_store.record_role_sighting(role_a["id"], "ats_sweep", seen_at="2026-01-01T00:00:00+00:00")
    user_store.record_role_sighting(role_a["id"], "ats_sweep", seen_at="2026-01-02T00:00:00+00:00")
    user_store.record_role_sighting(role_b["id"], "ats_sweep", seen_at="2026-01-01T00:00:00+00:00")

    batched = user_store.list_sightings_for_roles([role_a["id"], role_b["id"], role_c["id"]])

    assert len(batched[role_a["id"]]) == 2
    assert len(batched[role_b["id"]]) == 1
    assert batched[role_c["id"]] == []


def test_list_sightings_for_roles_empty_input():
    assert user_store.list_sightings_for_roles([]) == {}


# ---------------------------------------------------------------------------
# Role triage and freshness
# ---------------------------------------------------------------------------


def test_set_role_triage_rejects_unknown_verdict():
    user = _make_user("triage-invalid")
    role = _make_role(user["id"], _uniq("https://boards.example.com/triage"))

    with pytest.raises(ValueError):
        user_store.set_role_triage(user["id"], role["id"], "definitely-yes", "reason")


def test_set_role_triage_stores_verdict_reason_and_quote():
    user = _make_user("triage-valid")
    role = _make_role(user["id"], _uniq("https://boards.example.com/triage-valid"))

    reason = "Responsibilities describe owning the event pipeline."
    quote = "You will own our Kafka-based event pipeline end to end."
    updated = user_store.set_role_triage(
        user["id"],
        role["id"],
        "core",
        reason,
        quote=quote,
        brief_version=2,
    )
    assert updated["triage_verdict"] == "core"
    # triage_reason holds the reason verbatim -- nothing appended to it.
    assert updated["triage_reason"] == reason
    assert updated["triage_quote"] == quote
    assert updated["brief_version"] == 2

    reloaded = user_store.get_discovered_role_for_user(user["id"], role["id"])
    assert reloaded["triage_verdict"] == "core"
    assert reloaded["triage_reason"] == reason
    assert reloaded["triage_quote"] == quote


def test_triage_verdict_appears_in_list_output():
    # discover_list / discover_search render list_discovered_roles_for_user rows;
    # a verdict that never reaches those rows never reaches the user.
    from job_search_mcp.tool_rendering import role_line

    user = _make_user("triage-in-list")
    role = _make_role(user["id"], _uniq("https://boards.example.com/triage-list"))
    user_store.set_role_triage(user["id"], role["id"], "core", "Owns the pipeline.", quote="own it", brief_version=3)

    listed = user_store.list_discovered_roles_for_user(user["id"])
    row = next(r for r in listed if r["id"] == role["id"])
    assert row["triage_verdict"] == "core"
    assert row["triage_reason"] == "Owns the pipeline."
    assert "triage core" in role_line(row)


def test_role_detail_renders_triage_quote_and_brief_version():
    from job_search_mcp.tool_rendering import render_role_detail

    user = _make_user("triage-detail")
    role = _make_role(user["id"], _uniq("https://boards.example.com/triage-detail"))
    quote = "You will own our Kafka-based event pipeline end to end."
    user_store.set_role_triage(user["id"], role["id"], "core", "Owns the pipeline.", quote=quote, brief_version=4)

    stored = user_store.get_discovered_role_for_user(user["id"], role["id"])
    rendered = render_role_detail(stored)
    assert quote in rendered
    assert "brief v4" in rendered or "brief_version: 4" in rendered


def test_set_role_triage_quote_round_trips_byte_identical_with_special_characters():
    # A quote containing a double-quote and a "]" is exactly the case a
    # bracketed-suffix encoding inside triage_reason would have mangled.
    user = _make_user("triage-special-chars")
    role = _make_role(user["id"], _uniq("https://boards.example.com/triage-special"))

    reason = "Short reason."
    quote = 'The team said: "we own the pipeline end-to-end [on-call included]."'
    updated = user_store.set_role_triage(
        user["id"],
        role["id"],
        "core",
        reason,
        quote=quote,
    )
    assert updated["triage_reason"] == reason
    assert updated["triage_quote"] == quote

    reloaded = user_store.get_discovered_role_for_user(user["id"], role["id"])
    assert reloaded["triage_quote"] == quote
    assert reloaded["triage_reason"] == reason


def test_set_role_freshness_stores_json():
    user = _make_user("freshness")
    role = _make_role(user["id"], _uniq("https://boards.example.com/freshness"))

    user_store.set_role_freshness(role["id"], {"days_since_first_sighting": 10, "repost_count": 1})

    conn = user_store.get_db_connection()
    try:
        row = conn.execute("SELECT freshness_json FROM discovered_roles WHERE id = ?", (role["id"],)).fetchone()
    finally:
        conn.close()
    assert row["freshness_json"] is not None
    assert "days_since_first_sighting" in row["freshness_json"]


# ---------------------------------------------------------------------------
# Pipeline runs
# ---------------------------------------------------------------------------


def test_pipeline_run_create_get_update_list_round_trip():
    user = _make_user("pipeline-runs")
    run_id = _uniq("run")

    created = user_store.create_pipeline_run(
        run_id,
        "tailor_resume",
        user_id=user["id"],
        context={"request": {"role_id": 42}},
        completed_steps=["parse_resume"],
        tape=[{"task_id": "fit.evaluate", "completion": "ok"}],
        pending_task={"task_id": "tailor.rewrite_bullets"},
    )
    assert created["run_id"] == run_id
    assert created["status"] == "awaiting_completion"
    assert created["context"] == {"request": {"role_id": 42}}
    assert created["completed_steps"] == ["parse_resume"]
    assert created["tape"] == [{"task_id": "fit.evaluate", "completion": "ok"}]
    assert created["pending_task"] == {"task_id": "tailor.rewrite_bullets"}

    fetched = user_store.get_pipeline_run(run_id)
    assert fetched["context"] == {"request": {"role_id": 42}}

    updated = user_store.update_pipeline_run(
        run_id,
        status="running",
        completed_steps=["parse_resume", "analyze_jd"],
        pending_task=None,
    )
    assert updated["status"] == "running"
    assert updated["completed_steps"] == ["parse_resume", "analyze_jd"]
    assert updated["pending_task"] is None



def test_update_pipeline_run_unknown_field_raises():
    user = _make_user("pipeline-unknown-field")
    run_id = _uniq("run")
    user_store.create_pipeline_run(run_id, "fit_pipeline", user_id=user["id"], context={})

    with pytest.raises(ValueError):
        user_store.update_pipeline_run(run_id, bogus_field="nope")


def test_update_pipeline_run_unknown_run_raises():
    with pytest.raises(ValueError):
        user_store.update_pipeline_run(_uniq("missing-run"), status="running")


def test_create_pipeline_run_rejects_unknown_status():
    with pytest.raises(ValueError):
        user_store.create_pipeline_run(_uniq("run"), "fit_pipeline", context={}, status="bogus")
