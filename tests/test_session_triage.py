"""Session-first fit and triage.

`start_role_fit` / `continue_role_fit` let the fit judgement happen in the
caller's own session, via the `prepare_task` / `accept_completion` protocol
(`job_search_mcp/llm/session_executor.py`) and the resumable spine.
`prepare_triage` / `record_triage` do the same for `discover.triage`, a batch
verdict call. Each check is isolated so a pass proves the mechanism it names
fired, not that the outcome merely looked right.
"""

from __future__ import annotations

import json

import pytest

from job_search_mcp.llm.session_executor import CompletionInvalid
from job_search_mcp.pipelines import resumable
from job_search_mcp.services.discover_roles_service import DiscoverRolesService
from job_search_mcp.storage import user_store
from job_search_mcp.storage.cache_store import get_cache_store


# --------------------------------------------------------------------------
# Fixture inputs -- deliberately the same shapes test_resumable_pipeline.py
# uses for resume.parse / jd.analyze, since those are exercised here through
# the same real agents (ResumeParserAgent, JDAnalyzerAgent), just via a
# the resumable pipeline.
# --------------------------------------------------------------------------

RESUME_TEXT = (
    "Jane Doe\n"
    "Senior Backend Engineer\n\n"
    "Experience:\n"
    "- Staff Engineer, Example Corp (2019-2024): built event-driven services "
    "in Python on Kafka and AWS.\n\n"
    "Skills: Python, Kafka, AWS, Kubernetes, PostgreSQL\n"
)

JD_TEXT = (
    "We are hiring a Senior Backend Engineer to build distributed systems in "
    "Python. Required: Python, distributed systems, AWS. Preferred: Kafka, "
    "Kubernetes.\n"
)

RESUME_PARSE_JSON = {
    "skills": {
        "programming_languages": ["Python"],
        "frameworks": [],
        "tools": [],
        "databases": ["PostgreSQL"],
        "cloud_platforms": ["AWS"],
        "testing_tools": [],
        "other_technologies": ["Kafka", "Kubernetes"],
        "methodologies": [],
    },
    "experience": {
        "total_years": 5,
        "years_mentioned": ["2019-2024"],
        "job_titles": ["Staff Engineer"],
        "companies": ["Example Corp"],
        "summary": "Staff engineer building event-driven backend services.",
    },
    "education": [],
}

JD_ANALYZE_JSON = {
    "requirements": {
        "required_skills": ["Python", "distributed systems", "AWS"],
        "preferred_skills": ["Kafka", "Kubernetes"],
        "required_experience_years": 4,
        "required_education": [],
    },
    "responsibilities": ["Build distributed backend services"],
    "technologies": {"technologies": ["Python"], "tools": [], "frameworks": []},
    "role_info": {
        "job_title": "Senior Backend Engineer",
        "company": "Acme Corp",
        "role_type": "Full-time",
        "location": "Remote",
        "industry": "Software",
        "team_size": "8",
        "summary": "Own backend services end to end.",
    },
}

FIT_EVALUATE_JSON = {
    "fit_score": 8,
    "should_apply": True,
    "confidence": 0.85,
    "recommendations": ["Emphasise Kafka experience"],
    "matching_areas": ["Python: 5 years building backend services"],
    "missing_areas": ["No explicit distributed-systems keyword"],
}

JD_ANALYZE_JSON["must_haves"] = [
    {"quote": "Python", "terms": ["Python"], "years": None, "kind": "skill"},
    {"quote": "distributed systems", "terms": ["distributed systems"], "years": None, "kind": "skill"},
    {"quote": "AWS", "terms": ["AWS"], "years": None, "kind": "skill"},
]
FIT_EVALUATE_JSON["requirement_checks"] = [
    {"id": "M1", "status": "shown", "resume_quotes": ["built event-driven services in Python on Kafka and AWS"]},
    {"id": "M2", "status": "not_shown", "resume_quotes": []},
    {"id": "M3", "status": "shown", "resume_quotes": ["built event-driven services in Python on Kafka and AWS"]},
]


class FakeATSProvider:
    """A provider that never actually gets asked to search -- these tests
    only exercise the fit and triage entry points, not `search_roles`."""

    name = "ats_api"

    def fetch_stubs(self, _criteria, _max_results):
        return []


_seed_counter = {"n": 0}


def _seed_role(user_id: int, *, raw_text: str = JD_TEXT) -> dict:
    _seed_counter["n"] += 1
    url = f"https://jobs.example.com/session-triage/{user_id}/{_seed_counter['n']}"
    return user_store.save_or_merge_discovered_role_for_user(
        user_id,
        {
            "canonical_url": url,
            "source_urls": [url],
            "source_domain": "jobs.example.com",
            "company": "Acme Corp",
            "job_title": "Senior Backend Engineer",
            "location": "Remote",
            "remote_mode": "remote",
            "employment_type": "full_time",
            "apply_url": f"{url}/apply",
            "raw_text": raw_text,
            "matched_filters": [],
            "possible_blockers": [],
            "rank_score": 50,
        },
    )


def _fit_user(sub: str) -> dict:
    return {"id": user_store.LOCAL_USER_ID}


@pytest.fixture(autouse=True)
def _clear_cache():
    get_cache_store().clear_all()
    yield


# --------------------------------------------------------------------------
# Strict-key gap: the session path rejects what a lenient parse would fill in
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# start_role_fit / continue_role_fit -- what fit_prepare/fit_record use in the
# MCP tools. These suspend on EVERY model call
# in the fit pipeline in turn (resume.parse, jd.analyze, fit.evaluate), not
# just the last one -- see job_search_mcp/pipelines/resumable.py.
# --------------------------------------------------------------------------


def _drive_role_fit(service: DiscoverRolesService, user_id: int, role_id: int, result):
    """Answer every `resumable.Suspended` step with the canned completion for
    its task_id, via `continue_role_fit`, until a persisted dict comes back.
    """
    canned = {
        "resume.parse": RESUME_PARSE_JSON,
        "jd.analyze": JD_ANALYZE_JSON,
        "fit.evaluate": FIT_EVALUATE_JSON,
    }
    requested = []
    while isinstance(result, resumable.Suspended):
        requested.append(result.prepared_task.task_id)
        completion = json.dumps(canned[result.prepared_task.task_id])
        result = service.continue_role_fit(
            user_id, role_id, result.run_id, result.prepared_task.prepare_token, completion
        )
    assert isinstance(result, dict) and "evaluation" in result
    return result, requested


def test_start_role_fit_suspends_on_resume_parse_first_not_fit_evaluate():
    """`start_role_fit` must suspend on the very first model call a fresh run needs, which is resume.parse (or jd.analyze -- see
    `_TapeLLMService`'s own docstring on why call order between the two is
    not guaranteed -- but never fit.evaluate first, since that step has not
    even run yet).
    """
    user = _fit_user("session-fit-start-first-suspend")
    role = _seed_role(user["id"])
    service = DiscoverRolesService(provider=FakeATSProvider())

    result = service.start_role_fit(user["id"], role["id"], resume_text=RESUME_TEXT)

    assert isinstance(result, resumable.Suspended)
    assert result.prepared_task.task_id in {"resume.parse", "jd.analyze"}
    assert result.prepared_task.task_id != "fit.evaluate"
    assert result.run_id


def test_start_role_fit_raises_key_error_for_unknown_role():
    user = _fit_user("session-fit-start-missing")
    service = DiscoverRolesService(provider=FakeATSProvider())

    with pytest.raises(KeyError):
        service.start_role_fit(user["id"], 987654, resume_text=RESUME_TEXT)


def test_start_role_fit_rejects_a_role_without_stored_text():
    from job_search_mcp.storage.resume_store import ResumeUnavailable

    user = _fit_user("session-fit-start-empty")
    role = _seed_role(user["id"], raw_text="")
    service = DiscoverRolesService(provider=FakeATSProvider())

    with pytest.raises(ResumeUnavailable) as excinfo:
        service.start_role_fit(user["id"], role["id"], resume_text=RESUME_TEXT)
    assert excinfo.value.code == "no_jd_text"


def test_start_role_fit_and_continue_role_fit_reach_every_task_and_persist():
    """The full multi-turn exchange, end to end: three suspensions
    (resume.parse, jd.analyze, fit.evaluate, in whichever order the tape
    resolves them), then a persisted verdict -- proving the mechanism that
    makes fit_prepare/fit_record genuinely multi-turn, not just that a score
    eventually shows up.
    """
    user = _fit_user("session-fit-full-exchange")
    role = _seed_role(user["id"])
    service = DiscoverRolesService(provider=FakeATSProvider())

    first = service.start_role_fit(user["id"], role["id"], resume_text=RESUME_TEXT)
    result, requested = _drive_role_fit(service, user["id"], role["id"], first)

    assert sorted(requested) == ["fit.evaluate", "jd.analyze", "resume.parse"]
    assert result["evaluation"]["score"] == FIT_EVALUATE_JSON["fit_score"]
    assert result["evaluation"]["should_apply"] is True

    stored = user_store.get_discovered_role_for_user(user["id"], role["id"])
    assert stored["fit_score"] == FIT_EVALUATE_JSON["fit_score"]
    assert stored["fit_should_apply"] is True
    feedback = user_store.list_discovered_role_feedback_for_user(user["id"], role["id"])
    assert feedback[0]["decision"] == "fit_evaluated"


def test_continue_role_fit_rejects_a_run_started_for_a_different_role():
    user = _fit_user("session-fit-resumable-role-mismatch")
    role_a = _seed_role(user["id"])
    role_b = _seed_role(user["id"])
    service = DiscoverRolesService(provider=FakeATSProvider())

    started = service.start_role_fit(user["id"], role_a["id"], resume_text=RESUME_TEXT)
    assert isinstance(started, resumable.Suspended)

    with pytest.raises(ValueError, match="was started for role"):
        service.continue_role_fit(
            user["id"], role_b["id"], started.run_id, started.prepared_task.prepare_token, "{}"
        )
    # Nothing must have been persisted onto either role from the rejected call.
    assert user_store.get_discovered_role_for_user(user["id"], role_a["id"])["fit_score"] is None
    assert user_store.get_discovered_role_for_user(user["id"], role_b["id"])["fit_score"] is None


def test_continue_role_fit_rejects_an_unknown_run_id():
    user = _fit_user("session-fit-resumable-unknown-run")
    role = _seed_role(user["id"])
    service = DiscoverRolesService(provider=FakeATSProvider())

    with pytest.raises(resumable.RunNotFound):
        service.continue_role_fit(user["id"], role["id"], "not-a-real-run-id", "tok", "{}")


# --------------------------------------------------------------------------
# prepare_triage / record_triage
# --------------------------------------------------------------------------


def _triage_user_and_roles(sub: str, n: int = 2):
    user = _fit_user(sub)
    roles = []
    for i in range(n):
        url = f"https://jobs.example.com/triage/{sub}/{i}"
        roles.append(
            user_store.save_or_merge_discovered_role_for_user(
                user["id"],
                {
                    "canonical_url": url,
                    "source_urls": [url],
                    "source_domain": "jobs.example.com",
                    "company": f"TriageCo{i}",
                    "job_title": f"Backend Engineer {i}",
                    "raw_text": f"Responsibilities describe building and operating event pipelines, team {i}.",
                },
            )
        )
    return user, roles


def test_prepare_triage_and_record_triage_round_trip():
    user, roles = _triage_user_and_roles("session-triage-basic", n=2)
    role_ids = [role["id"] for role in roles]
    service = DiscoverRolesService(provider=FakeATSProvider())

    prepared = service.prepare_triage(
        user["id"],
        role_ids,
        "Event-driven backend systems",
        "Responsibilities describe building or operating event pipelines.",
    )
    assert prepared.task_id == "discover.triage"
    assert str(role_ids[0]) in prepared.human or roles[0]["company"] in prepared.human

    completion = json.dumps(
        {
            "verdicts": [
                {
                    "id": role_ids[0],
                    "verdict": "core",
                    "quote": "Responsibilities describe building and operating event pipelines, team 0.",
                    "reason": "Directly builds and operates event pipelines",
                },
                {"id": role_ids[1], "verdict": "unclear", "quote": None, "reason": "Too vague to tell"},
            ]
        }
    )

    result = service.record_triage(user["id"], role_ids, prepared.prepare_token, completion)

    by_id = {role["id"]: role for role in result["roles"]}
    assert by_id[role_ids[0]]["triage_verdict"] == "core"
    assert by_id[role_ids[0]]["triage_quote"].startswith("Responsibilities describe")
    assert by_id[role_ids[1]]["triage_verdict"] == "unclear"
    assert by_id[role_ids[1]]["triage_quote"] is None

    stored = user_store.get_discovered_role_for_user(user["id"], role_ids[0])
    assert stored["triage_verdict"] == "core"
    assert stored["triage_reason"] == "Directly builds and operates event pipelines"


def test_record_triage_rejects_ids_that_dont_match_the_prepared_batch():
    """Both verdicts carry a valid quote, so a rejection here can only be the
    id-set check firing -- not the missing-quote check."""
    user, roles = _triage_user_and_roles("session-triage-id-mismatch", n=2)
    role_ids = [role["id"] for role in roles]
    service = DiscoverRolesService(provider=FakeATSProvider())

    prepared = service.prepare_triage(
        user["id"], role_ids, "Event-driven backend systems", "test"
    )

    # Both entries name role_ids[0]; role_ids[1] never appears.
    completion = json.dumps(
        {
            "verdicts": [
                {"id": role_ids[0], "verdict": "core", "quote": "Responsibilities describe building and operating event pipelines, team 0.", "reason": "x"},
                {"id": role_ids[0], "verdict": "adjacent", "quote": "Responsibilities describe building and operating event pipelines, team 0.", "reason": "x"},
            ]
        }
    )

    with pytest.raises(CompletionInvalid) as excinfo:
        service.record_triage(user["id"], role_ids, prepared.prepare_token, completion)
    message = str(excinfo.value)
    assert "prepared batch" in message
    assert str(role_ids[1]) in message  # names the missing id specifically

    # Nothing was written for either role -- the batch is rejected as a whole.
    assert user_store.get_discovered_role_for_user(user["id"], role_ids[0])["triage_verdict"] is None


def test_record_triage_rejects_a_verdict_with_no_supporting_quote():
    """The id set matches exactly, so a rejection here can only be the
    missing-quote check firing -- not the id-set check."""
    user, roles = _triage_user_and_roles("session-triage-missing-quote", n=1)
    role_ids = [roles[0]["id"]]
    service = DiscoverRolesService(provider=FakeATSProvider())

    prepared = service.prepare_triage(
        user["id"], role_ids, "Event-driven backend systems", "test"
    )

    completion = json.dumps(
        {"verdicts": [{"id": role_ids[0], "verdict": "core", "quote": None, "reason": "Looks central"}]}
    )

    with pytest.raises(CompletionInvalid) as excinfo:
        service.record_triage(user["id"], role_ids, prepared.prepare_token, completion)
    assert "quote" in str(excinfo.value)
    assert user_store.get_discovered_role_for_user(user["id"], role_ids[0])["triage_verdict"] is None


def test_record_triage_allows_unclear_with_no_quote():
    """The one verdict that is explicitly allowed to carry no quote
    (discover.triage.md rule 4): "unclear" is a legitimate answer, not a
    violation of rule 3."""
    user, roles = _triage_user_and_roles("session-triage-unclear-ok", n=1)
    role_ids = [roles[0]["id"]]
    service = DiscoverRolesService(provider=FakeATSProvider())

    prepared = service.prepare_triage(
        user["id"], role_ids, "Event-driven backend systems", "test"
    )
    completion = json.dumps(
        {"verdicts": [{"id": role_ids[0], "verdict": "unclear", "quote": None, "reason": "Too vague"}]}
    )

    result = service.record_triage(user["id"], role_ids, prepared.prepare_token, completion)

    assert result["roles"][0]["triage_verdict"] == "unclear"
