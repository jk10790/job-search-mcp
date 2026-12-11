"""BriefService: authoring, compiling through the session path, hard filters and proposals."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List
from unittest.mock import Mock, patch

import pytest

from job_search_mcp.llm.session_executor import CompletionInvalid
from job_search_mcp.services import brief_service
from job_search_mcp.services.brief_service import (
    BriefError,
    BriefService,
    evaluate_hard_filters,
    filter_roles,
)
from job_search_mcp.storage import user_store


def _uniq(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _make_user() -> Dict[str, Any]:
    return {"id": user_store.LOCAL_USER_ID}


PREPARED: List[str] = []


@pytest.fixture(autouse=True)
def _record_prepared_prompts(monkeypatch):
    """Rendering stays real; the list only records which prompts were rendered."""
    PREPARED.clear()
    real = brief_service.prepare_task

    def recording(task_id, **variables):
        PREPARED.append(task_id)
        return real(task_id, **variables)

    monkeypatch.setattr(brief_service, "prepare_task", recording)


def _compile(payload: Dict[str, Any] = None, body_yaml: str = None):
    """Compile through the surviving session path: save, prepare, answer, record.

    Returns the `CompiledBrief` `record_compiled_brief` produced -- the same
    object a real search later reads back via `get_active_compiled`. There is
    no headless compile to shortcut through any more.
    """
    body_yaml = BRIEF_YAML if body_yaml is None else body_yaml
    user = _make_user()
    service = BriefService()
    saved = service.save_new_version(user["id"], body_yaml)
    prepared = service.prepare_compile_brief(body_yaml)
    answer = COMPILE_PAYLOAD if payload is None else payload
    return service.record_compiled_brief(
        prepared.prepare_token, json.dumps(answer), user_id=user["id"], version=saved["version"]
    )["compiled"]


# ---------------------------------------------------------------------------
# A full staff-level brief and its compiled form
# ---------------------------------------------------------------------------

BRIEF_YAML = """\
level:
  floor: staff
  ladder: ic
  rationale: "Leaving over growth ceiling; lateral Senior wastes the move."
domain:
  core: [event-driven, kafka, distributed-systems, java, aws]
  must_be_central: true
product_context:
  shapes: [two-sided-marketplace, matching, dispatch, routing, entitlements]
  test: "backend is the product, not a cost center"
scope:
  signals: [rfc, cross-team architecture, mentoring without headcount]
tooling_culture:
  requires: [claude-code, cursor, ai-assisted-dev-normalized]
  evidence_required: true
location:
  remote_first: hard
  onsite_ok: [ashburn-va, dc-metro]
  note: "local base is clearance-gated contractors"
immigration:
  h1b_transfer: required
  cap_exempt_ok: true
  i140_porting: strong_bonus
interview:
  want: [practical-repo-coding, ai-allowed-and-evaluated, architecture-deep-dive]
  avoid: [two-leetcode-mediums, take-home-over-4h, algorithm-recall]
constraints:
  named_tension: "candidate-friendly loops <-> settled sponsorship"
  intersection_watchlist: [netflix, stripe, datadog, shopify, gitlab]
"""

# A realistic brief.compile response for the brief above, hand-built to follow
# every rule in job_search_mcp/prompts/library/brief.compile.md (title fragments
# are literal lowercase text a posting title would contain; hard/bonus split
# matches "hard" vs the brief's bonus fields; the H-1B/interview tension is
# recorded rather than resolved).
COMPILE_PAYLOAD: Dict[str, Any] = {
    "role_families": ["platform_infrastructure", "software_engineering"],
    "seniority": "staff",
    "title_positive": ["staff", "principal", "lead"],
    "title_negative": ["manager", "director", "head of"],
    # Rules 7 and 8: the brief's `onsite_ok` means the mode set must permit
    # onsite/hybrid, with include_locations doing the geographic narrowing, and
    # the fragments must be literal posting text ("ashburn"), not slugs
    # ("ashburn-va", "dc-metro"), which no posting location line contains.
    "remote_modes": ["remote", "hybrid", "onsite"],
    "include_locations": ["ashburn", "washington", "arlington", "reston"],
    "exclude_locations": [],
    "must_have_keywords": ["kafka", "distributed systems", "event-driven"],
    "avoid_keywords": [],
    "hard_filters": [
        {
            "clause": "level.floor: staff, ladder: ic -- reject management titles and lateral Senior moves",
            "test": "reject roles below Staff level or on the people-management ladder",
        },
        {
            "clause": "domain.core must be central, not a footnote",
            "test": "reject roles where distributed systems/Kafka work is peripheral",
        },
        {
            "clause": "location.remote_first hard; onsite_ok Ashburn VA / DC metro only",
            "test": "reject roles outside remote or the DC metro area",
        },
        {
            "clause": "immigration.h1b_transfer required",
            "test": "reject roles whose employer cannot support an H-1B transfer",
        },
    ],
    "scoring_emphasis": [
        {
            "clause": "product_context.shapes: two-sided marketplace, matching, dispatch, routing, entitlements",
            "weight": "high",
        },
        {"clause": "tooling_culture requires AI-assisted dev normalized", "weight": "medium"},
    ],
    "research_questions": [
        {
            "question": "Does the team use Claude Code or Cursor as a normalized part of the workflow?",
            "answerable_from": "engineering blog or careers page",
        },
        {
            "question": "Does the interview loop avoid two LeetCode-medium rounds?",
            "answerable_from": "Glassdoor/Blind interview reports",
        },
    ],
    "core_domain": "Event-driven distributed backend systems (Kafka, Java, AWS) that are the product, not a cost center.",
    "centrality_test": "The role's core responsibilities are building or operating event-driven distributed systems, not a passing mention of Kafka.",
    "unresolved_tensions": ["candidate-friendly loops <-> settled sponsorship"],
    "exclude_postings": [],
}

SENIOR_ROLE = {
    "job_title": "Senior Backend Engineer",
    "company": "Foo Corp",
    "location": "Remote",
    "remote_mode": "remote",
    "raw_text": "Build distributed systems with Kafka and Java on AWS. Event-driven architecture.",
}

MANAGER_ROLE = {
    "job_title": "Engineering Manager, Distributed Systems",
    "company": "Bar Inc",
    "location": "Ashburn, VA",
    "remote_mode": "onsite",
    "raw_text": "Lead a team building Kafka-based event-driven distributed systems on AWS with Java.",
}

STAFF_ROLE = {
    "job_title": "Staff Software Engineer, Distributed Systems",
    "company": "Baz LLC",
    "location": "Remote",
    "remote_mode": "remote",
    "raw_text": "Own the Kafka event-driven distributed systems platform in Java on AWS. Fully remote.",
}

# Staff-titled and otherwise clean, but the location is neither remote nor in
# include_locations -- must be rejected by the *location* clause specifically,
# not the level clause, to prove _find_clause doesn't collapse every
# rejection onto whichever hard_filters entry sorts first.
OUT_OF_ZONE_STAFF_ROLE = {
    "job_title": "Staff Backend Engineer, Distributed Systems",
    "company": "Qux Corp",
    "location": "Austin, TX",
    "remote_mode": "",
    "raw_text": "Own the Kafka event-driven distributed systems platform in Java on AWS.",
}

LEVEL_CLAUSE = COMPILE_PAYLOAD["hard_filters"][0]["clause"]
LOCATION_CLAUSE = COMPILE_PAYLOAD["hard_filters"][2]["clause"]


# ---------------------------------------------------------------------------
# Acceptance criterion 1: compiling the doc's brief rejects/accepts as stated
# ---------------------------------------------------------------------------


def test_compiling_the_brief_rejects_senior_and_manager_accepts_staff():
    compiled = _compile()

    senior_verdict = evaluate_hard_filters(compiled, SENIOR_ROLE)
    manager_verdict = evaluate_hard_filters(compiled, MANAGER_ROLE)
    staff_verdict = evaluate_hard_filters(compiled, STAFF_ROLE)

    # Senior: title_negative is ["manager", "director", "head of"] -- it does
    # NOT contain "senior", so this role can only be rejected by the
    # seniority-floor ordinal comparison (inferred "senior" band < required
    # "staff" band). Assert the reason text names that mechanism, not just
    # that some clause was returned, and that the clause is the exact level
    # clause -- not a loose substring hit against the domain/location/
    # immigration clauses.
    assert senior_verdict.accepted is False
    assert senior_verdict.clause == LEVEL_CLAUSE
    assert "below the required floor" in senior_verdict.reason
    assert "senior" in senior_verdict.reason.lower()

    # Manager: rejected via the title_negative fragment "manager", a
    # different mechanism than the Senior case above, but citing the same
    # underlying level/ladder clause.
    assert manager_verdict.accepted is False
    assert manager_verdict.clause == LEVEL_CLAUSE
    assert "matches excluded fragment 'manager'" in manager_verdict.reason

    assert staff_verdict.accepted is True
    assert staff_verdict.clause is None


def test_a_role_rejected_by_location_cites_the_location_clause_not_the_level_clause():
    compiled = _compile()

    verdict = evaluate_hard_filters(compiled, OUT_OF_ZONE_STAFF_ROLE)

    assert verdict.accepted is False
    assert verdict.clause == LOCATION_CLAUSE
    assert verdict.clause != LEVEL_CLAUSE
    assert "location" in verdict.reason.lower()


def test_filter_roles_batches_the_same_roles_with_correct_clause_per_rejection():
    compiled = _compile()

    result = filter_roles(compiled, [SENIOR_ROLE, MANAGER_ROLE, STAFF_ROLE, OUT_OF_ZONE_STAFF_ROLE])

    assert [role["job_title"] for role in result["accepted"]] == [STAFF_ROLE["job_title"]]
    clauses_by_title = {entry["role"]["job_title"]: entry["clause"] for entry in result["rejected"]}
    assert clauses_by_title == {
        SENIOR_ROLE["job_title"]: LEVEL_CLAUSE,
        MANAGER_ROLE["job_title"]: LEVEL_CLAUSE,
        OUT_OF_ZONE_STAFF_ROLE["job_title"]: LOCATION_CLAUSE,
    }


def test_compiled_brief_builds_a_discover_search_criteria_from_the_compiled_fields():
    from job_search_mcp.services.discover_roles_service import DiscoverSearchCriteria

    compiled = _compile()

    criteria = compiled.build_search_criteria()

    assert isinstance(criteria, DiscoverSearchCriteria)
    assert criteria.seniority == "staff"
    assert criteria.role_families == COMPILE_PAYLOAD["role_families"]
    assert criteria.must_have_keywords == COMPILE_PAYLOAD["must_have_keywords"]
    # Fields the dataclass has no room for are not silently dropped -- they
    # are still reachable on the CompiledBrief that produced these kwargs.
    assert compiled.hard_filters == COMPILE_PAYLOAD["hard_filters"]
    assert compiled.research_questions == COMPILE_PAYLOAD["research_questions"]


# ---------------------------------------------------------------------------
# Malformed input never silently compiles to empty (match-everything) criteria
# ---------------------------------------------------------------------------


def test_malformed_yaml_raises_before_spending_a_completion():
    service = BriefService()

    with pytest.raises(BriefError, match="not valid YAML"):
        service.prepare_compile_brief("level: {floor: staff")  # unclosed flow mapping

    assert PREPARED == []


def test_non_mapping_yaml_raises_a_clear_error():
    service = BriefService()

    with pytest.raises(BriefError, match="mapping"):
        service.prepare_compile_brief("- just\n- a\n- list\n")


def test_compile_response_missing_a_required_key_raises_naming_it():
    incomplete = dict(COMPILE_PAYLOAD)
    del incomplete["hard_filters"]

    # Refused at the completion boundary (the task schema), before anything is
    # persisted -- and again by the service's own payload check if it got past.
    with pytest.raises(CompletionInvalid, match="hard_filters"):
        _compile(incomplete)

    from job_search_mcp.services import brief_service as bs

    with pytest.raises(BriefError, match="hard_filters"):
        bs._compiled_brief_from_payload(incomplete)


def test_compile_response_that_is_not_an_object_raises():
    with pytest.raises(Exception):
        _compile(["not", "an", "object"])


# ---------------------------------------------------------------------------
# Acceptance criterion 2: accepting a proposal creates version N+1, leaves N
# ---------------------------------------------------------------------------


def test_accepting_a_proposal_creates_version_n_plus_1_and_leaves_n_readable():
    user = _make_user()
    service = BriefService()

    v1 = service.save_new_version(user["id"], BRIEF_YAML)
    assert v1["version"] == 1
    service.accept_version(user["id"], 1)

    proposal = user_store.create_brief_proposal(
        user_id=user["id"],
        brief_id=v1["id"],
        diff_yaml="domain:\n  avoid: [fintech]\n",
        rationale="You have dismissed three fintech roles citing domain mismatch.",
        evidence=[{"role": "Foo — SWE", "reason": "fintech domain"}],
    )

    merged_yaml = BRIEF_YAML + "\ndomain_avoid: [fintech]\n"
    result = service.accept_proposal(user["id"], proposal["id"], merged_yaml)

    assert result["proposal"]["status"] == "accepted"
    assert result["brief"]["version"] == 2
    assert result["brief"]["body_yaml"] == merged_yaml

    # Version 1 is untouched and still readable.
    original = service.get_brief_version(user["id"], 1)
    assert original["body_yaml"] == BRIEF_YAML
    assert original["accepted_at"] is not None

    versions = service.list_brief_versions(user["id"])
    assert {row["version"] for row in versions} == {1, 2}


def test_rejecting_a_proposal_never_creates_a_new_version():
    user = _make_user()
    service = BriefService()
    v1 = service.save_new_version(user["id"], BRIEF_YAML)

    proposal = user_store.create_brief_proposal(
        user_id=user["id"],
        brief_id=v1["id"],
        diff_yaml="domain:\n  avoid: [fintech]\n",
        rationale="rationale",
        evidence=[],
    )

    with patch.object(user_store, "save_brief", side_effect=AssertionError("save_brief must not run on rejection")):
        decided = service.reject_proposal(proposal["id"])

    assert decided["status"] == "rejected"
    assert service.list_brief_versions(user["id"]) == [v1]


# ---------------------------------------------------------------------------
# Acceptance criterion 3: no write to a brief without an accepted proposal
# ---------------------------------------------------------------------------


def test_dismissal_flow_never_reaches_save_brief_even_when_a_proposal_is_raised():
    user = _make_user()
    service = BriefService()

    # Create the brief row with the real save_brief *before* patching it --
    # the dismissal-handling path itself must never call save_brief.
    v1 = service.save_new_version(user["id"], BRIEF_YAML)

    dismissals = [
        {"company": "A", "title": "SWE", "reason": "fintech domain mismatch", "dismissed_at": "2026-08-01"},
        {"company": "B", "title": "SWE II", "reason": "fintech domain mismatch", "dismissed_at": "2026-08-02"},
        {"company": "C", "title": "Backend Eng", "reason": "fintech domain mismatch", "dismissed_at": "2026-08-03"},
    ]
    completion = json.dumps(
        {
            "has_proposal": True,
            "diff_yaml": "domain:\n  avoid: [fintech]\n",
            "rationale": "Three dismissals cited fintech domain mismatch.",
            "evidence": [{"role": "A — SWE", "reason": "fintech domain", "dismissed_at": "2026-08-01"}],
        }
    )

    with patch.object(
        user_store, "save_brief", side_effect=AssertionError("save_brief is not reachable from dismissal handling")
    ):
        prepared = service.prepare_propose_brief_edit(BRIEF_YAML, dismissals)
        assert prepared is not None
        proposal = service.record_brief_edit_proposal(
            prepared.prepare_token, completion, user_id=user["id"], brief_id=v1["id"]
        )

    assert proposal is not None
    assert proposal["status"] == "proposed"
    assert proposal["diff_yaml"] == "domain:\n  avoid: [fintech]\n"

    # The proposal really was persisted (the patch only blocked save_brief).
    stored = user_store.list_brief_proposals(user["id"])
    assert any(row["id"] == proposal["id"] for row in stored)


def test_dismissal_flow_below_threshold_makes_no_write_either():
    service = BriefService()

    dismissals = [
        {"company": "A", "title": "SWE", "reason": "fintech domain mismatch"},
        {"company": "B", "title": "SWE II", "reason": "fintech domain mismatch"},
    ]

    with patch.object(user_store, "save_brief", side_effect=AssertionError("must not run")), patch.object(
        user_store, "create_brief_proposal", side_effect=AssertionError("must not run below threshold")
    ):
        result = service.prepare_propose_brief_edit(BRIEF_YAML, dismissals)

    assert result is None
    assert PREPARED == []


# ---------------------------------------------------------------------------
# Acceptance criterion 4: fewer than three dismissals -> no proposal, no call
# ---------------------------------------------------------------------------


def test_two_matching_dismissals_makes_no_model_call_session_path():
    service = BriefService()

    dismissals = [
        {"company": "A", "title": "SWE", "reason": "fintech domain mismatch"},
        {"company": "B", "title": "SWE II", "reason": "fintech domain mismatch"},
    ]

    prepared = service.prepare_propose_brief_edit(BRIEF_YAML, dismissals)

    assert prepared is None
    assert PREPARED == []


def test_three_dismissals_with_different_reasons_do_not_qualify():
    service = BriefService()

    dismissals = [
        {"company": "A", "title": "SWE", "reason": "fintech domain mismatch"},
        {"company": "B", "title": "SWE II", "reason": "onsite required"},
        {"company": "C", "title": "Backend Eng", "reason": "no visa sponsorship"},
    ]

    assert service.prepare_propose_brief_edit(BRIEF_YAML, dismissals) is None
    assert PREPARED == []


# ---------------------------------------------------------------------------
# Session path: prepare_task -> session model answers -> record_*
# ---------------------------------------------------------------------------


def test_session_compile_round_trip_persists_onto_the_existing_version():
    user = _make_user()
    service = BriefService()

    version_row = service.save_new_version(user["id"], BRIEF_YAML)
    prepared = service.prepare_compile_brief(BRIEF_YAML)

    assert prepared.task_id == "brief.compile"
    assert BRIEF_YAML in prepared.human

    completion_text = json.dumps(COMPILE_PAYLOAD)
    result = service.record_compiled_brief(
        prepared.prepare_token, completion_text, user_id=user["id"], version=version_row["version"]
    )

    assert result["compiled"].seniority == "staff"
    stored = service.get_brief_version(user["id"], version_row["version"])
    assert stored["derived_criteria"]["seniority"] == "staff"
    assert stored["derived_criteria"]["hard_filters"] == COMPILE_PAYLOAD["hard_filters"]


def test_session_propose_diff_round_trip_persists_a_proposal_not_a_brief_write():
    user = _make_user()
    service = BriefService()
    v1 = service.save_new_version(user["id"], BRIEF_YAML)

    dismissals = [
        {"company": "A", "title": "SWE", "reason": "fintech domain mismatch"},
        {"company": "B", "title": "SWE II", "reason": "fintech domain mismatch"},
        {"company": "C", "title": "Backend Eng", "reason": "fintech domain mismatch"},
    ]
    prepared = service.prepare_propose_brief_edit(BRIEF_YAML, dismissals)
    assert prepared is not None
    assert prepared.task_id == "brief.propose_diff"

    completion_text = json.dumps(
        {
            "has_proposal": True,
            "diff_yaml": "domain:\n  avoid: [fintech]\n",
            "rationale": "Three dismissals cited fintech domain mismatch.",
            "evidence": [{"role": "A — SWE", "reason": "fintech domain mismatch", "dismissed_at": ""}],
        }
    )

    with patch.object(
        user_store, "save_brief", side_effect=AssertionError("session propose path must not write the brief")
    ):
        proposal = service.record_brief_edit_proposal(
            prepared.prepare_token, completion_text, user_id=user["id"], brief_id=v1["id"]
        )

    assert proposal is not None
    assert proposal["status"] == "proposed"


def test_session_propose_diff_model_declines_returns_none():
    user = _make_user()
    service = BriefService()
    v1 = service.save_new_version(user["id"], BRIEF_YAML)

    dismissals = [
        {"company": "A", "title": "SWE", "reason": "fintech domain mismatch"},
        {"company": "B", "title": "SWE II", "reason": "fintech domain mismatch"},
        {"company": "C", "title": "Backend Eng", "reason": "fintech domain mismatch"},
    ]
    prepared = service.prepare_propose_brief_edit(BRIEF_YAML, dismissals)
    completion_text = json.dumps({"has_proposal": False, "diff_yaml": None, "rationale": "Not enough signal.", "evidence": []})

    proposal = service.record_brief_edit_proposal(
        prepared.prepare_token, completion_text, user_id=user["id"], brief_id=v1["id"]
    )

    assert proposal is None


def test_active_compiled_reads_the_persisted_criteria_without_a_model_call(monkeypatch):
    """The brief's hard filters must be enforceable on every sweep.

    `record_compiled_brief` already persists the compiled form, so enforcement
    needs no compile at search time.
    """
    from job_search_mcp.services import brief_service as bs

    service = bs.BriefService()
    monkeypatch.setattr(
        bs.user_store,
        "get_active_brief",
        # The real shape: what record_compiled_brief persisted, i.e. compiled.raw.
        lambda _uid: {"version": 3, "derived_criteria": COMPILE_PAYLOAD},
    )

    compiled = service.get_active_compiled(7)

    assert compiled is not None
    assert compiled.seniority == "staff"
    assert PREPARED == []


def test_active_compiled_is_none_when_the_brief_was_never_compiled(monkeypatch):
    """A search must still run; it just cannot filter on uncompiled clauses."""

    from job_search_mcp.services import brief_service as bs

    service = bs.BriefService()
    monkeypatch.setattr(
        bs.user_store, "get_active_brief", lambda _uid: {"version": 1, "derived_criteria": {}}
    )

    assert service.get_active_compiled(7) is None


def test_active_compiled_survives_unreadable_criteria(monkeypatch):

    from job_search_mcp.services import brief_service as bs

    service = bs.BriefService()
    monkeypatch.setattr(
        bs.user_store,
        "get_active_brief",
        lambda _uid: {"version": 2, "derived_criteria": {"seniority": object()}},
    )

    assert service.get_active_compiled(7) is None


def test_a_brief_clause_actually_removes_roles_from_a_sweep(monkeypatch):
    """The point of the brief: a clause the user wrote drops roles.

    The compiled brief was previously stored and never consulted by a search,
    so "no management titles" shaped the query at most and filtered nothing.
    """

    from job_search_mcp.services import brief_service as bs
    from job_search_mcp.services.discover_roles_service import (
        DiscoverRolesService,
        DiscoverSearchCriteria,
    )

    compiled = bs._compiled_brief_from_payload(COMPILE_PAYLOAD)

    service = DiscoverRolesService.__new__(DiscoverRolesService)
    service.cache = Mock(peek=Mock(return_value=None), sweep_expired=Mock(), put=Mock())
    service.provider = Mock(name_="test")
    service.ensure_available = lambda: None
    service._expiry = lambda _h: None
    service._query_cache_key = lambda *a: "k"
    service._rank_role = lambda role, n: (1.0, [], [])
    service._search_ats_structured = lambda n, stub_filter=None: [
        {"canonical_url": "https://boards.example.com/staff", "job_title": "Staff Software Engineer", "company": "Acme", "location": "Remote - US", "remote_mode": "remote", "raw_text": "kafka distributed systems"},
        {"canonical_url": "https://boards.example.com/manager", "job_title": "Engineering Manager", "company": "Acme", "raw_text": "lead a team"},
    ]
    monkeypatch.setattr(
        "job_search_mcp.services.discover_roles_service.save_or_merge_discovered_role_for_user",
        lambda _uid, role: {**role, "id": 1},
    )
    monkeypatch.setattr(
        "job_search_mcp.services.discover_roles_service.record_role_sighting", lambda *a, **k: None
    )

    criteria = DiscoverSearchCriteria(search_intent="staff backend", page_size=20)
    result = service.search_roles(1, criteria, compiled_brief=compiled)

    titles = [r["job_title"] for r in result["roles"]]
    assert "Staff Software Engineer" in titles
    assert "Engineering Manager" not in titles, "the brief's title_negative clause must drop it"
    assert any("Dropped 1 by your brief" in w for w in result["warnings"])


def test_a_sweep_without_a_brief_is_unfiltered(monkeypatch):

    from job_search_mcp.services.discover_roles_service import (
        DiscoverRolesService,
        DiscoverSearchCriteria,
    )

    service = DiscoverRolesService.__new__(DiscoverRolesService)
    service.cache = Mock(peek=Mock(return_value=None), sweep_expired=Mock(), put=Mock())
    service.provider = Mock(name_="test")
    service.ensure_available = lambda: None
    service._expiry = lambda _h: None
    service._query_cache_key = lambda *a: "k"
    service._rank_role = lambda role, n: (1.0, [], [])
    service._search_ats_structured = lambda n, stub_filter=None: [
        {"canonical_url": "https://boards.example.com/manager", "job_title": "Engineering Manager", "company": "Acme", "raw_text": "lead a team"},
    ]
    monkeypatch.setattr(
        "job_search_mcp.services.discover_roles_service.save_or_merge_discovered_role_for_user",
        lambda _uid, role: {**role, "id": 1},
    )
    monkeypatch.setattr(
        "job_search_mcp.services.discover_roles_service.record_role_sighting", lambda *a, **k: None
    )

    result = service.search_roles(1, DiscoverSearchCriteria(search_intent="anything", page_size=20))

    assert [r["job_title"] for r in result["roles"]] == ["Engineering Manager"]
    assert result["warnings"] == []


# ---------------------------------------------------------------------------
# Sweep-level coverage of every hard-filter clause, against roles shaped like
# a real structured ATS posting (`_structured_from_ats_stub`): job_title,
# company, location, remote_mode, raw_text. A filter reading a differently
# named key than the producer emits would silently never fire; these catch it.
# ---------------------------------------------------------------------------

REMOTE_CLAUSE_TEXT = "remote.mode: remote only"
EXCLUDE_LOC_CLAUSE_TEXT = "location.exclude: Texas is off the table"
INCLUDE_LOC_CLAUSE_TEXT = "location.include: onsite only in the DC metro"
AVOID_CLAUSE_TEXT = "domain.avoid: no crypto shops"
MUST_CLAUSE_TEXT = "domain.core: Kafka work must be central"


def _sweep_payload(**overrides):
    """A compiled-brief payload where each clause has a distinct, greppable text
    and every unrelated check is neutralised, so only the clause under test can
    reject a role."""
    payload = dict(COMPILE_PAYLOAD)
    payload.update(
        seniority="any",
        title_positive=[],
        title_negative=[],
        remote_modes=[],
        include_locations=[],
        exclude_locations=[],
        must_have_keywords=[],
        avoid_keywords=[],
        hard_filters=[
            {"clause": REMOTE_CLAUSE_TEXT, "test": "t"},
            {"clause": EXCLUDE_LOC_CLAUSE_TEXT, "test": "t"},
            {"clause": INCLUDE_LOC_CLAUSE_TEXT, "test": "t"},
            {"clause": AVOID_CLAUSE_TEXT, "test": "t"},
            {"clause": MUST_CLAUSE_TEXT, "test": "t"},
        ],
    )
    payload.update(overrides)
    return payload


def _posting(title="Staff Software Engineer", **overrides):
    role = {
        "canonical_url": "https://boards.example.com/" + re.sub(r"\W+", "-", title.lower()),
        "job_title": title,
        "company": "Acme",
        "location": "Remote - US",
        "remote_mode": "remote",
        "raw_text": "We build kafka pipelines and distributed systems.",
    }
    role.update(overrides)
    return role


def _run_sweep(monkeypatch, payload, roles):

    from job_search_mcp.services import brief_service as bs
    from job_search_mcp.services.discover_roles_service import (
        DiscoverRolesService,
        DiscoverSearchCriteria,
    )

    compiled = bs._compiled_brief_from_payload(payload)
    service = DiscoverRolesService.__new__(DiscoverRolesService)
    service.cache = Mock(peek=Mock(return_value=None), sweep_expired=Mock(), put=Mock())
    service.provider = Mock(name_="test")
    service.ensure_available = lambda: None
    service._expiry = lambda _h: None
    service._query_cache_key = lambda *a: "k"
    service._rank_role = lambda role, n: (1.0, [], [])
    service._search_ats_structured = lambda n, stub_filter=None: [dict(r) for r in roles]
    monkeypatch.setattr(
        "job_search_mcp.services.discover_roles_service.save_or_merge_discovered_role_for_user",
        lambda _uid, role: {**role, "id": 1},
    )
    monkeypatch.setattr(
        "job_search_mcp.services.discover_roles_service.record_role_sighting", lambda *a, **k: None
    )
    result = service.search_roles(
        1, DiscoverSearchCriteria(search_intent="staff backend", page_size=20), compiled_brief=compiled
    )
    reasons = {
        entry["role"]["job_title"]: entry["reason"] for entry in bs.filter_roles(compiled, roles)["rejected"]
    }
    return result, reasons


def _assert_dropped_by(result, reasons, title, clause, reason_fragment):
    assert title not in [r["job_title"] for r in result["roles"]]
    drop_warnings = [w for w in result["warnings"] if "Dropped" in w]
    assert len(drop_warnings) == 1
    assert f"1 for {clause}" in drop_warnings[0]
    # Only the clause under test is cited -- not any of the other four.
    for other in (
        REMOTE_CLAUSE_TEXT,
        EXCLUDE_LOC_CLAUSE_TEXT,
        INCLUDE_LOC_CLAUSE_TEXT,
        AVOID_CLAUSE_TEXT,
        MUST_CLAUSE_TEXT,
    ):
        if other != clause:
            assert other not in drop_warnings[0]
    assert reason_fragment in reasons[title]


def test_sweep_control_role_satisfying_every_clause_survives_untouched(monkeypatch):
    payload = _sweep_payload(
        seniority="staff",
        title_positive=["staff"],
        title_negative=["manager"],
        remote_modes=["remote"],
        include_locations=["dc-metro"],
        exclude_locations=["texas"],
        must_have_keywords=["kafka"],
        avoid_keywords=["crypto"],
    )
    role = _posting()
    result, reasons = _run_sweep(monkeypatch, payload, [role])

    assert reasons == {}
    assert [r["job_title"] for r in result["roles"]] == ["Staff Software Engineer"]
    assert not any("Dropped" in w for w in result["warnings"])
    assert result["roles"][0]["raw_text"] == role["raw_text"]


def test_sweep_remote_mode_clause_drops_an_onsite_role(monkeypatch):
    payload = _sweep_payload(remote_modes=["remote"])
    onsite = _posting("Staff Platform Engineer", location="Austin, TX", remote_mode="onsite")
    ok = _posting()
    result, reasons = _run_sweep(monkeypatch, payload, [onsite, ok])

    assert [r["job_title"] for r in result["roles"]] == ["Staff Software Engineer"]
    _assert_dropped_by(
        result, reasons, "Staff Platform Engineer", REMOTE_CLAUSE_TEXT, "remote mode 'onsite' is not in"
    )


def test_sweep_exclude_location_clause_drops_a_matching_role(monkeypatch):
    payload = _sweep_payload(exclude_locations=["Texas"])
    texan = _posting("Staff Platform Engineer", location="Austin, Texas", remote_mode="onsite")
    result, reasons = _run_sweep(monkeypatch, payload, [texan, _posting()])

    assert [r["job_title"] for r in result["roles"]] == ["staff software engineer".title()]
    _assert_dropped_by(
        result, reasons, "Staff Platform Engineer", EXCLUDE_LOC_CLAUSE_TEXT, "matches excluded location 'Texas'"
    )


def test_sweep_include_location_clause_drops_a_nonmatching_onsite_role(monkeypatch):
    payload = _sweep_payload(include_locations=["ashburn"])
    elsewhere = _posting("Staff Platform Engineer", location="Denver, CO", remote_mode="onsite")
    near = _posting("Staff Backend Engineer", location="Ashburn, VA", remote_mode="onsite")
    result, reasons = _run_sweep(monkeypatch, payload, [elsewhere, near])

    assert [r["job_title"] for r in result["roles"]] == ["Staff Backend Engineer"]
    _assert_dropped_by(
        result, reasons, "Staff Platform Engineer", INCLUDE_LOC_CLAUSE_TEXT, "matches none of ['ashburn']"
    )


def test_sweep_include_locations_exempts_remote_roles(monkeypatch):
    # evaluate_hard_filters skips the include-location test for remote roles on
    # purpose: a remote role has no place to be near.
    payload = _sweep_payload(include_locations=["ashburn"])
    remote = _posting(location="Denver, CO", remote_mode="remote")
    result, reasons = _run_sweep(monkeypatch, payload, [remote])

    assert reasons == {}
    assert [r["job_title"] for r in result["roles"]] == ["Staff Software Engineer"]
    assert not any("Dropped" in w for w in result["warnings"])


def test_sweep_avoid_keyword_in_the_body_drops_a_role(monkeypatch):
    payload = _sweep_payload(avoid_keywords=["crypto"])
    bad = _posting("Staff Platform Engineer", raw_text="kafka at a Crypto exchange")
    result, reasons = _run_sweep(monkeypatch, payload, [bad, _posting()])

    assert [r["job_title"] for r in result["roles"]] == ["Staff Software Engineer"]
    _assert_dropped_by(
        result, reasons, "Staff Platform Engineer", AVOID_CLAUSE_TEXT, "avoided keyword 'crypto'"
    )


def test_sweep_must_have_keywords_drops_a_role_with_no_hit(monkeypatch):
    payload = _sweep_payload(must_have_keywords=["kafka", "event-driven"])
    miss = _posting("Staff Platform Engineer", raw_text="We build mobile apps.")
    title_hit = _posting("Staff Kafka Engineer", raw_text="We build mobile apps.")
    result, reasons = _run_sweep(monkeypatch, payload, [miss, title_hit, _posting()])

    titles = [r["job_title"] for r in result["roles"]]
    assert "Staff Platform Engineer" not in titles
    # A hit in the title alone, or in the body alone, is enough.
    assert "Staff Kafka Engineer" in titles and "Staff Software Engineer" in titles
    _assert_dropped_by(
        result, reasons, "Staff Platform Engineer", MUST_CLAUSE_TEXT, "none of the required keywords"
    )


def test_sweep_role_with_unknown_remote_mode_is_not_rejected_by_the_remote_clause(monkeypatch):
    # `_structured_from_ats_stub` defaults remote_mode to the string "unknown"
    # when the provider could not tell. That is "no evidence either way" and
    # must not be treated as a mode outside the brief's allowed set.
    payload = _sweep_payload(remote_modes=["remote"])
    unknown = _posting(location="", remote_mode="unknown")
    result, reasons = _run_sweep(monkeypatch, payload, [unknown])

    assert reasons == {}
    assert [r["job_title"] for r in result["roles"]] == ["Staff Software Engineer"]


# ---------------------------------------------------------------------------
# Location filtering: onsite allowances must actually admit onsite roles.
#
# Two independent defects used to kill the user's own `onsite_ok` list. (1) The
# compiler turned `remote_first: hard` into `remote_modes: ["remote"]` alone,
# and the mode gate runs before locations, so every onsite/hybrid role died
# before include_locations was ever consulted. (2) The compiler emitted slugs
# ("ashburn-va", "dc-metro") that no posting location line contains, so even
# past the mode gate the clause admitted nothing. brief.compile.md rules 7 and
# 8 fix the compiler; `_normalise_location` makes the separator half of (2)
# survivable in the evaluator regardless of what the model emits.
# ---------------------------------------------------------------------------

# The brief's own location allowance, compiled per rules 7 and 8.
ONSITE_ALLOWED_MODES = ["remote", "hybrid", "onsite"]
ONSITE_ALLOWED_PLACES = ["ashburn", "washington", "arlington"]


def test_sweep_an_onsite_role_in_an_allowed_place_survives_a_live_mode_gate(monkeypatch):
    """The headline case: the mode gate is live (it permits onsite) and the
    location clause narrows. Ashburn survives; Denver is dropped, and by the
    *include-location* clause -- not the remote clause, which now permits the
    mode and must therefore cite nothing."""
    payload = _sweep_payload(
        remote_modes=ONSITE_ALLOWED_MODES, include_locations=ONSITE_ALLOWED_PLACES
    )
    near = _posting("Staff Backend Engineer", location="Ashburn, VA", remote_mode="onsite")
    elsewhere = _posting("Staff Platform Engineer", location="Denver, CO", remote_mode="onsite")
    result, reasons = _run_sweep(monkeypatch, payload, [near, elsewhere])

    assert [r["job_title"] for r in result["roles"]] == ["Staff Backend Engineer"]
    _assert_dropped_by(
        result,
        reasons,
        "Staff Platform Engineer",
        INCLUDE_LOC_CLAUSE_TEXT,
        f"matches none of {ONSITE_ALLOWED_PLACES}",
    )
    # The role that survived was not merely absent from the drop list: nothing
    # rejected it at all.
    assert "Staff Backend Engineer" not in reasons


def test_an_include_location_slug_still_matches_a_real_posting_location():
    """`_normalise_location`: "ashburn-va" must admit "Ashburn, VA".

    The prompt asks for literal fragments, but a prompt is not a guarantee --
    a slug will reach `evaluate_hard_filters` eventually, and a separator
    difference alone must not be what drops the role.
    """
    from job_search_mcp.services import brief_service as bs

    compiled = bs._compiled_brief_from_payload(
        _sweep_payload(remote_modes=ONSITE_ALLOWED_MODES, include_locations=["ashburn-va"])
    )
    verdict = evaluate_hard_filters(
        compiled, _posting("Staff Backend Engineer", location="Ashburn, VA", remote_mode="onsite")
    )

    assert verdict.accepted is True, verdict.reason
    assert verdict.clause is None


def test_an_exclude_location_slug_still_drops_a_real_posting_location():
    """The same normalisation on the exclusion side, where a miss is worse:
    "austin-tx" must still drop "Austin, TX" rather than surface a role in a
    place the user ruled out."""
    from job_search_mcp.services import brief_service as bs

    compiled = bs._compiled_brief_from_payload(
        _sweep_payload(remote_modes=ONSITE_ALLOWED_MODES, exclude_locations=["austin-tx"])
    )
    verdict = evaluate_hard_filters(
        compiled, _posting("Staff Backend Engineer", location="Austin, TX", remote_mode="onsite")
    )

    assert verdict.accepted is False
    assert verdict.clause == EXCLUDE_LOC_CLAUSE_TEXT
    assert "matches excluded location 'austin-tx'" in verdict.reason


def test_normalisation_does_not_invent_geography():
    """Deliberate non-goal: separators are unified, places are not resolved.

    "dc-metro" normalises to "dc metro", which "Washington, DC" does not
    contain, and it must stay that way -- mapping a metro name onto the cities
    inside it needs a gazetteer, and guessing would admit roles the brief never
    named. That gap is rule 8's job in the compiler, which is why the compiled
    fragments are city names.
    """
    from job_search_mcp.services import brief_service as bs

    compiled = bs._compiled_brief_from_payload(
        _sweep_payload(remote_modes=ONSITE_ALLOWED_MODES, include_locations=["dc-metro"])
    )
    verdict = evaluate_hard_filters(
        compiled, _posting("Staff Backend Engineer", location="Washington, DC", remote_mode="onsite")
    )

    assert verdict.accepted is False
    assert verdict.clause == INCLUDE_LOC_CLAUSE_TEXT
    assert "matches none of ['dc-metro']" in verdict.reason


def test_the_remote_mode_gate_still_rejects_an_onsite_role_in_an_allowed_place():
    """Why the mode check stays *before* the location check.

    A brief that genuinely means remote-only, while naming places for its
    hybrid preference, must keep rejecting onsite roles -- even ones inside
    include_locations. Letting the location clause admit a mode the brief
    excluded would be the same defect in the more harmful direction.
    """
    from job_search_mcp.services import brief_service as bs

    compiled = bs._compiled_brief_from_payload(
        _sweep_payload(remote_modes=["remote"], include_locations=ONSITE_ALLOWED_PLACES)
    )
    verdict = evaluate_hard_filters(
        compiled, _posting("Staff Backend Engineer", location="Ashburn, VA", remote_mode="onsite")
    )

    assert verdict.accepted is False
    assert verdict.clause == REMOTE_CLAUSE_TEXT
    assert "remote mode 'onsite' is not in ['remote']" in verdict.reason


# The user's own brief: `remote_first: hard` plus `onsite_ok: [ashburn-va,
# dc-metro]`. Both of these were dropped before the fix.
ONSITE_ASHBURN_STAFF_ROLE = {
    "job_title": "Staff Software Engineer, Platform",
    "company": "Dulles Data",
    "location": "Ashburn, VA",
    "remote_mode": "onsite",
    "raw_text": "Own the Kafka event-driven distributed systems platform in Java on AWS, onsite in Ashburn.",
}

HYBRID_DC_STAFF_ROLE = {
    "job_title": "Staff Platform Engineer, Streaming",
    "company": "Potomac Systems",
    "location": "Washington, DC",
    "remote_mode": "hybrid",
    "raw_text": "Build event-driven distributed systems on Kafka and Java. Hybrid, three days in our DC office.",
}


def test_the_users_own_brief_shape_admits_an_onsite_role_in_its_onsite_ok_list():
    """Regression for the reported defect, end to end from BRIEF_YAML.

    `location.remote_first: hard` with `onsite_ok: [ashburn-va, dc-metro]` used
    to compile to `remote_modes: ["remote"]` and slug locations, so an onsite
    Ashburn role and a hybrid DC role -- roles the user explicitly said yes to
    -- were both rejected with "remote mode 'onsite' is not in ['remote']".
    This is the exact case that was broken, so it is the one that must not
    silently regress.
    """
    compiled = _compile()

    # The compiled criteria themselves must honour the allowance (rule 8), or
    # no amount of evaluator robustness helps.
    assert "onsite" in compiled.remote_modes and "hybrid" in compiled.remote_modes
    assert not any("-" in fragment for fragment in compiled.include_locations), (
        "rule 7: include_locations must be literal posting text, not slugs"
    )

    ashburn = evaluate_hard_filters(compiled, ONSITE_ASHBURN_STAFF_ROLE)
    dc = evaluate_hard_filters(compiled, HYBRID_DC_STAFF_ROLE)

    assert ashburn.accepted is True, f"{ashburn.clause}: {ashburn.reason}"
    assert ashburn.clause is None and ashburn.reason is None
    assert dc.accepted is True, f"{dc.clause}: {dc.reason}"

    # Still a hard filter, not a free-for-all: the same brief drops an onsite
    # role outside the allowance, and by the location clause.
    denver = evaluate_hard_filters(
        compiled, {**ONSITE_ASHBURN_STAFF_ROLE, "location": "Denver, CO"}
    )
    assert denver.accepted is False
    assert denver.clause == LOCATION_CLAUSE
    assert "matches none of" in denver.reason

    batch = filter_roles(compiled, [ONSITE_ASHBURN_STAFF_ROLE, HYBRID_DC_STAFF_ROLE, STAFF_ROLE])
    assert [r["job_title"] for r in batch["accepted"]] == [
        ONSITE_ASHBURN_STAFF_ROLE["job_title"],
        HYBRID_DC_STAFF_ROLE["job_title"],
        STAFF_ROLE["job_title"],
    ]
    assert batch["rejected"] == []


@pytest.mark.parametrize("body", ["::: not yaml [", "just a sentence of prose", "- a\n- b\n", "{unclosed: ["])
def test_save_new_version_refuses_text_that_is_not_a_brief(body):
    user = _make_user()
    service = BriefService()

    with pytest.raises(BriefError):
        service.save_new_version(user["id"], body)

    assert user_store.list_brief_versions(user["id"]) == []


def test_compile_answer_without_exclude_postings_is_refused_not_read_as_none():
    from job_search_mcp.services import brief_service as bs

    answer = {key: value for key, value in COMPILE_PAYLOAD.items() if key != "exclude_postings"}

    with pytest.raises(CompletionInvalid, match="exclude_postings"):
        _compile(answer)
    with pytest.raises(BriefError, match="exclude_postings"):
        bs._compiled_brief_from_payload(answer, require_exclusions=True)


def test_record_compiled_brief_refuses_a_missing_exclude_postings_even_past_the_schema_check(monkeypatch):
    from job_search_mcp.services import brief_service as bs

    answer = {key: value for key, value in COMPILE_PAYLOAD.items() if key != "exclude_postings"}
    monkeypatch.setattr(bs, "accept_completion", lambda _token, _completion: answer)
    user = _make_user()
    service = BriefService()
    saved = service.save_new_version(user["id"], BRIEF_YAML)

    with pytest.raises(BriefError, match="exclude_postings"):
        service.record_compiled_brief("token", "{}", user_id=user["id"], version=saved["version"])


def test_a_brief_stored_without_exclude_postings_still_loads_with_no_exclusions(monkeypatch):
    from job_search_mcp.services import brief_service as bs

    legacy = {key: value for key, value in COMPILE_PAYLOAD.items() if key != "exclude_postings"}
    monkeypatch.setattr(bs.user_store, "get_active_brief", lambda _uid: {"version": 1, "derived_criteria": legacy})

    compiled = BriefService().get_active_compiled(7)

    assert compiled is not None and compiled.exclude_postings == []


def test_the_compile_prompt_ties_seniority_to_what_the_brief_states():
    prompt = BriefService().prepare_compile_brief(BRIEF_YAML).system
    assert "seniority comes only from a level the brief states" in prompt
    assert '"any" (or the lowest level named)' in prompt


@pytest.mark.parametrize("scope_term", ["us", "united states"])
def test_a_country_term_admits_only_remote_roles_never_an_onsite_office(scope_term):
    from job_search_mcp.services import brief_service as bs

    compiled = bs._compiled_brief_from_payload(
        _sweep_payload(remote_modes=["remote", "hybrid", "onsite"], include_locations=["new york", scope_term])
    )
    verdict = lambda **kw: bs.evaluate_hard_filters(compiled, _posting(**kw)).accepted

    assert not verdict(location="San Mateo, California, United States", remote_mode="onsite")
    assert not verdict(location="McLean, VA, US", remote_mode="hybrid")
    assert not verdict(location="Long Beach, CA", remote_mode="onsite")
    assert verdict(location="New York, NY", remote_mode="onsite")
    assert verdict(location="Remote - US", remote_mode="remote")
    assert verdict(location="United States", remote_mode="remote")


def test_a_workday_role_whose_location_never_resolved_does_not_pass_a_brief_that_names_places():
    from job_search_mcp.services import brief_service as bs
    from job_search_mcp.services.discovery.ats_provider import _apply_workday_detail, fetch_workday_jobs
    from job_search_mcp.services.discovery.source_catalog import TrackedCompany

    company = TrackedCompany(
        name="Capital One", enabled=True, provider="workday", careers_url="https://example.wd12.myworkdayjobs.com/Careers",
        api_url="https://example.wd12.myworkdayjobs.com/wday/cxs/example/Careers/jobs", tags=[], sponsorship_policy="unknown",
    )
    unresolved = fetch_workday_jobs(
        [{"title": "Front-end Engineer 4", "externalPath": "/job/McLean/Front-end-Engineer_R1", "locationsText": "4 Locations"}],
        company, company.api_url,
    )[0]
    hydrated = dict(unresolved)
    _apply_workday_detail(hydrated, {"jobPostingInfo": {"jobDescription": "Build UIs. " * 60, "location": "McLean, VA",
                                                         "additionalLocations": ["San Francisco, CA", "Cambridge, MA"]}})
    compiled = bs._compiled_brief_from_payload(
        _sweep_payload(remote_modes=["remote", "hybrid", "onsite"], include_locations=["new york"])
    )

    def role(stub, **kw):
        return {"job_title": stub["title"], "location": stub["location"], "remote_mode": str(stub.get("remote_mode") or "unknown"),
                "raw_text": "", **kw}

    assert [r["rejected"] for r in [bs.filter_roles(compiled, [role(unresolved)])]][0][0]["reason"].startswith("location could not be resolved")
    assert bs.filter_roles(compiled, [role(hydrated)])["rejected"][0]["reason"].startswith("location 'mclean, va;")
    # the stub-level check before hydration still gives an unresolved location the benefit of the doubt
    assert bs.evaluate_hard_filters(compiled, role(unresolved)).accepted
    nyc = dict(hydrated, location="New York, NY", locations=["New York, NY"], remote_mode="onsite")
    assert bs.filter_roles(compiled, [role(nyc)])["accepted"]
    assert bs.filter_roles(compiled, [role(unresolved, location="Remote - US", remote_mode="remote")])["accepted"]
