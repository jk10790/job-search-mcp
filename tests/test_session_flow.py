"""The whole workflow -- search, triage, fit, tailor -- completes through the session alone.

Every model completion is supplied by the test the way a Claude session would
supply it, and every operation runs with socket creation blocked, so nothing
here can reach a network or a hosted model. The exact task ids asked at each
stage are asserted, so a step that quietly degrades instead of asking the
session fails here rather than passing with nothing exercised.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from job_search_mcp.pipelines import resumable
from job_search_mcp.pipelines.context import FitRequest, PipelineServices, TailorRequest
from job_search_mcp.services.discover_roles_service import DiscoverRolesService, DiscoverSearchCriteria
from job_search_mcp.storage import resume_store, user_store
from job_search_mcp.storage.cache_store import get_cache_store
from job_search_mcp.tools import common
from job_search_mcp.tools import triage as triage_tools

USER_ID = user_store.LOCAL_USER_ID

RESUME_TEXT = (
    "Jane Doe\n"
    "Senior Backend Engineer\n\n"
    "Experience:\n"
    "- Staff Engineer, Example Corp (2019-2024): built event-driven services "
    "in Python on Kafka and AWS.\n\n"
    "Skills: Python, Kafka, AWS, Kubernetes, PostgreSQL\n"
    "Education: BSc Computer Science, Example University (2015).\n"
)

# Long enough (>= discover_min_extracted_text_chars, 350) to satisfy the ATS
# stub's own-body fast path (`_structured_from_ats_stub`) without ever
# falling back to `_structured_from_hit`, which would fetch the URL over the
# (blocked) network.
JD_TEXT = (
    "We are hiring a Senior Backend Engineer to build distributed systems in "
    "Python. Required: Python, distributed systems, AWS. Preferred: Kafka, "
    "Kubernetes. Responsibilities describe building and operating "
    "event-driven pipelines end to end, owning the Kafka topics that carry "
    "order events between services, and being the person on call when a "
    "partition rebalances badly. This is the centre of the job, not a "
    "footnote in the tech-stack list. " * 2
)

RESUME_PARSE_JSON: Dict[str, Any] = {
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

JD_ANALYZE_JSON: Dict[str, Any] = {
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

FIT_EVALUATE_JSON: Dict[str, Any] = {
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

# Deliberately consistent with RESUME_TEXT (same employer, years, skills), so
# the rules-based validator finds no unsupported claim and `enforce_grounding`
# never has a reason to call a model of its own.
TAILORED_RESUME_TEXT = (
    "# Jane Doe\n"
    "Senior Backend Engineer\n\n"
    "# Professional Experience\n"
    "**Staff Engineer**, Example Corp (2019-2024)\n"
    "- Built event-driven backend services in Python on Kafka and AWS.\n\n"
    "# Skills\n"
    "Python, Kafka, AWS, Kubernetes, PostgreSQL\n"
)

HUMANIZED_RESUME_TEXT = (
    "# Jane Doe\n"
    "Senior Backend Engineer\n\n"
    "# Professional Experience\n"
    "**Staff Engineer**, Example Corp (2019-2024)\n"
    "- Built and operated event-driven backend services in Python, running on Kafka and AWS.\n\n"
    "# Skills\n"
    "Python, Kafka, AWS, Kubernetes, PostgreSQL\n"
)

_JSON_TASK_IDS = {"resume.parse", "jd.analyze", "fit.evaluate"}


def _text_for(task_id: str) -> str:
    """The raw completion text a session would type back for `task_id`."""
    canned: Dict[str, Any] = {
        "resume.parse": RESUME_PARSE_JSON,
        "jd.analyze": JD_ANALYZE_JSON,
        "fit.evaluate": FIT_EVALUATE_JSON,
    }
    if task_id in canned:
        return json.dumps(canned[task_id])
    if task_id == "resume.humanize":
        return HUMANIZED_RESUME_TEXT
    if task_id.startswith("tailor."):
        return TAILORED_RESUME_TEXT
    raise AssertionError(f"no canned session answer for task_id {task_id!r}")


def _blow_up_on_socket(*_args: Any, **_kwargs: Any):
    raise AssertionError("a real network socket was opened -- the workflow must only use local storage and prompt rendering")


class FakeATSProvider:
    """An ATS feed served from memory: deterministic stubs, no HTTP fetch."""

    name = "ats_api"

    def __init__(self, stubs: List[dict]):
        self._stubs = stubs

    def fetch_stubs(self, _criteria, max_results, stub_filter=None):
        return self._stubs[:max_results]


def _seed_stub() -> dict:
    return {
        "title": "Staff Backend Engineer, Event Platform",
        "url": "https://boards.example.com/acme/staff-backend-event-platform",
        "company": "Acme Corp",
        "location": "Remote - United States",
        "source_domain": "boards.example.com",
        "source_quality": "public_ats",
        "posted_at": "2026-08-30T12:00:00Z",
        "employment_type": "Full-time",
        "apply_url": "https://boards.example.com/acme/staff-backend-event-platform/apply",
        "description_text": JD_TEXT,
        "remote_mode": "remote",
        "matched_filters": ["software_engineering"],
        "req_id": "REQ-1001",
    }


@pytest.fixture(autouse=True)
def _clear_cache():
    get_cache_store().clear_all()
    yield


@pytest.fixture(autouse=True)
def _saved_resume():
    resume_store.save_resume(RESUME_TEXT, "test fixture")


def _drive(result: resumable.RunResult, *, requested: List[str]) -> resumable.Finished:
    """Answer every `Suspended` state with the session's canned completion, recording each task id asked for."""
    while isinstance(result, resumable.Suspended):
        requested.append(result.prepared_task.task_id)
        text = _text_for(result.prepared_task.task_id)
        result = resumable.resume(result.run_id, result.prepared_task.prepare_token, text, PipelineServices())
    assert isinstance(result, resumable.Finished)
    return result


def test_workflow_completes_through_the_session_alone():
    with patch("socket.socket", side_effect=_blow_up_on_socket):
        # 1. Search: deterministic retrieval, no model asked anything.
        search_service = DiscoverRolesService(provider=FakeATSProvider([_seed_stub()]))
        criteria = DiscoverSearchCriteria(
            search_intent="distributed systems backend",
            role_families=["software_engineering"],
            seniority="staff",
        )
        search_result = search_service.search_roles(USER_ID, criteria)

        assert search_result["result_source"] == "fresh_search"
        assert len(search_result["roles"]) == 1
        role = search_result["roles"][0]
        role_id = role["id"]
        assert role["company"] == "Acme Corp"
        assert role["fit_score"] is None  # nothing has judged it yet

        # 2. Triage: prompt out, session answers, verdict written.
        triage_service = DiscoverRolesService(provider=FakeATSProvider([]))
        prepared_triage = triage_service.prepare_triage(
            USER_ID,
            [role_id],
            core_domain="Event-driven distributed backend systems",
            centrality_test="Responsibilities describe building or operating event pipelines.",
        )
        assert prepared_triage.task_id == "discover.triage"

        triage_completion = json.dumps(
            {
                "verdicts": [
                    {
                        "id": role_id,
                        "verdict": "core",
                        "quote": "Responsibilities describe building and operating event-driven pipelines end to end",
                        "reason": "Directly builds and owns the Kafka event pipeline",
                    }
                ]
            }
        )
        triage_result = triage_service.record_triage(USER_ID, [role_id], prepared_triage.prepare_token, triage_completion)

        assert triage_result["roles"][0]["triage_verdict"] == "core"
        assert user_store.get_discovered_role_for_user(USER_ID, role_id)["triage_verdict"] == "core"

        # 3. Fit: every completion -- resume.parse, jd.analyze, fit.evaluate -- comes from the session.
        fit_request = FitRequest(
            jd_text=role["raw_text"],
            company=role["company"],
            job_title=role["job_title"],
            job_url=role.get("apply_url") or role.get("canonical_url"),
            resume_text=RESUME_TEXT,
            local_user_id=USER_ID,
            discovered_role_id=role_id,
        )
        requested_fit: List[str] = []
        fit_result = _drive(resumable.start_fit(fit_request, PipelineServices()), requested=requested_fit)
        assert requested_fit == ["resume.parse", "jd.analyze", "fit.evaluate"]
        assert fit_result.context.evaluation.score == FIT_EVALUATE_JSON["fit_score"]
        assert fit_result.context.evaluation.should_apply is True

        # 4. Tailor. The parser and analyzer cache their output by input, and this run shares the
        # fit run's inputs, so the cache is cleared for the stage to ask the session again.
        get_cache_store().clear_all()
        tailor_request = TailorRequest(
            jd_text=role["raw_text"],
            company=role["company"],
            job_title=role["job_title"],
            job_url=role.get("apply_url") or role.get("canonical_url"),
            resume_text=RESUME_TEXT,
            local_user_id=USER_ID,
            discovered_role_id=role_id,
            track_application=False,
        )
        requested_tailor: List[str] = []
        tailor_result = _drive(resumable.start_tailor(tailor_request, PipelineServices()), requested=requested_tailor)

        assert requested_tailor == ["resume.parse", "jd.analyze", "fit.evaluate", "tailor.medium", "resume.humanize"]

        context = tailor_result.context
        assert context.evaluation.score == FIT_EVALUATE_JSON["fit_score"]
        assert context.tailored_resume.strip() == HUMANIZED_RESUME_TEXT.strip()
        assert context.validation is not None
        assert resumable.get_run(tailor_result.run_id)["status"] == "completed"


def test_search_makes_no_network_call_and_no_model_call():
    with patch("socket.socket", side_effect=_blow_up_on_socket):
        service = DiscoverRolesService(provider=FakeATSProvider([_seed_stub()]))
        result = service.search_roles(
            USER_ID,
            DiscoverSearchCriteria(search_intent="distributed systems backend", role_families=["software_engineering"]),
        )
    assert len(result["roles"]) == 1


def test_fit_prepare_and_fit_record_complete_through_the_mcp_tools(monkeypatch):
    """`fit_prepare`/`fit_record` -- the tools a session calls -- reach a persisted verdict in exactly three turns."""
    role = user_store.save_or_merge_discovered_role_for_user(
        USER_ID,
        {
            "canonical_url": "https://boards.example.com/mcp-fit/1",
            "source_urls": ["https://boards.example.com/mcp-fit/1"],
            "source_domain": "boards.example.com",
            "company": "Acme Corp",
            "job_title": "Staff Backend Engineer",
            "raw_text": JD_TEXT,
        },
    )
    monkeypatch.setattr(common, "_service", lambda: DiscoverRolesService(provider=FakeATSProvider([])))

    requested_tasks: List[str] = []
    with patch("socket.socket", side_effect=_blow_up_on_socket):
        response = triage_tools.fit_prepare(role["id"])
        for _ in range(6):  # generous bound; the real exchange is exactly 3 turns
            if response.startswith("fit recorded for"):
                break
            task_match = re.search(r"task: (\S+)", response)
            run_match = re.search(r"run_id: (\S+)", response)
            token_match = re.search(r"prepare_token: (\S+)", response)
            assert task_match and run_match and token_match, f"unexpected fit_prepare/fit_record shape: {response!r}"
            task_id = task_match.group(1)
            requested_tasks.append(task_id)
            response = triage_tools.fit_record(role["id"], run_match.group(1), token_match.group(1), _text_for(task_id))
        else:
            raise AssertionError(f"fit exchange did not finish within 6 turns; last response: {response!r}")

    assert requested_tasks == ["resume.parse", "jd.analyze", "fit.evaluate"]
    assert f"{FIT_EVALUATE_JSON['fit_score']}/10" in response
    assert "should_apply=True" in response

    stored = user_store.get_discovered_role_for_user(USER_ID, role["id"])
    assert stored["fit_score"] == FIT_EVALUATE_JSON["fit_score"]
    assert stored["fit_should_apply"] is True
    feedback = user_store.list_discovered_role_feedback_for_user(USER_ID, role["id"])
    assert feedback[0]["decision"] == "fit_evaluated"
