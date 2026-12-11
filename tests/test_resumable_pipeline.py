"""Pipeline suspend and resume.

`resumable.py` lets the fit and tailor pipelines run with every model
completion supplied by the caller's own session rather than a hosted
provider. These tests exercise the real pipelines and the real agents under
them -- only the model completion itself is faked, via the same
`prepare_task` / `accept_completion` surface. Nothing here builds a provider.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from job_search_mcp.agents.resume_humanizer_agent import ResumeHumanizerAgent
from job_search_mcp.agents.resume_tailor_agent import ResumeTailorAgent
from job_search_mcp.llm.pipeline import PipelineSuspended
from job_search_mcp.models.agent_models import AnalyzedJD, ParsedResume
from job_search_mcp.models.resume import FitEvaluation
from job_search_mcp.pipelines import context_serialization as cs
from job_search_mcp.pipelines import resumable
from job_search_mcp.pipelines.context import FitContext, FitRequest, PipelineServices, TailorRequest
from job_search_mcp.pipelines.definitions import build_fit_pipeline
from job_search_mcp.storage.cache_store import get_cache_store

# --------------------------------------------------------------------------
# Fixture inputs and canned "session answers" -- one dict of already-parsed
# values (what a real provider would eventually produce) and, derived from
# it, the raw text a session would type back for each task.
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

# Deliberately the same facts as RESUME_TEXT (same years, same employer, same
# skills) so the rules-based validator (`validation/rules.py`) finds no
# unsupported claim -- `enforce_grounding` (steps.py) only calls the model
# when a claim is flagged, and that call site is one whose broad
# `except Exception` would silently swallow a `NeedsCompletion` rather than
# suspend (enforce_grounding is not on the PipelineSuspended path). Keeping
# this fixture clean keeps the test exercising the real suspend path instead
# of masking it behind that pre-existing degrade.
TAILORED_RESUME_TEXT = (
    "# Jane Doe\n"
    "Senior Backend Engineer\n\n"
    "# Professional Experience\n"
    "**Staff Engineer**, Example Corp (2019-2024)\n"
    "- Built event-driven backend services in Python on Kafka and AWS.\n\n"
    "# Skills\n"
    "Python, Kafka, AWS, Kubernetes, PostgreSQL\n"
)

# `resume.humanize` (steps.py's `humanize`, optional): the humanizer falls
# back to the un-humanized draft if the result comes back under 70% of the
# tailored draft's length, so this stays close to `TAILORED_RESUME_TEXT` in
# length -- long enough that a genuine answer isn't mistaken for a failure,
# distinct enough that a test can tell it apart from the un-humanized draft.
HUMANIZED_RESUME_TEXT = (
    "# Jane Doe\n"
    "Senior Backend Engineer\n\n"
    "# Professional Experience\n"
    "**Staff Engineer**, Example Corp (2019-2024)\n"
    "- Built and operated event-driven backend services in Python, running on Kafka and AWS.\n\n"
    "# Skills\n"
    "Python, Kafka, AWS, Kubernetes, PostgreSQL\n"
)

_JSON_TASK_IDS = {
    "resume.parse",
    "jd.analyze",
    "fit.evaluate",
}


def _text_for(task_id: str) -> str:
    """The raw completion text a session would submit for `task_id`.

    JSON tasks get `json.dumps` of the canned parsed value; `tailor.<x>` and
    `resume.humanize` are text tasks and are submitted as-is.
    """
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
    raise AssertionError(f"no canned answer for task_id {task_id!r}")


class _CannedProvider:
    """A stand-in `services.llm_service` whose `run_task` returns the same
    canned, already-parsed values `_text_for` encodes as text -- as if a real
    provider answered instantly. Used only for the direct, non-resumable
    comparison run; the resumable runs never call `run_task` on anything.
    """

    def __init__(self) -> None:
        self.calls: List[str] = []

    def run_task(self, task_id: str, **variables: Any) -> Any:
        self.calls.append(task_id)
        text = _text_for(task_id)
        return json.loads(text) if task_id in _JSON_TASK_IDS else text


def _fresh_services() -> PipelineServices:
    """A brand-new `PipelineServices`, as a fresh process would build one."""
    return PipelineServices()


def _drive(
    result: resumable.RunResult,
    *,
    services_factory=_fresh_services,
    requested: Optional[List[str]] = None,
) -> resumable.Finished:
    """Answer every `Suspended` state until the run finishes.

    A fresh `services` is built for
    every `resume()` call -- nothing from the previous attempt is reused --
    which is exactly what a real cross-process resume would look like.

    When `requested` is given, the task id of every `Suspended` state is
    appended to it, in order -- so a caller can assert on *which* completions
    the run actually asked for, not merely that it reached `Finished`.
    """
    while isinstance(result, resumable.Suspended):
        if requested is not None:
            requested.append(result.prepared_task.task_id)
        text = _text_for(result.prepared_task.task_id)
        result = resumable.resume(
            result.run_id, result.prepared_task.prepare_token, text, services_factory()
        )
    assert isinstance(result, resumable.Finished)
    return result


def _fit_request() -> FitRequest:
    return FitRequest(jd_text=JD_TEXT, resume_text=RESUME_TEXT)


def _tailor_request() -> TailorRequest:
    return TailorRequest(jd_text=JD_TEXT, resume_text=RESUME_TEXT, track_application=False)


# --------------------------------------------------------------------------
# Fit pipeline
# --------------------------------------------------------------------------


def test_fit_pipeline_resumable_matches_provider_backed_run():
    """Suspend/resume produces an evaluation identical to a direct provider-backed run."""
    provider = _CannedProvider()
    services = PipelineServices(llm_service=provider)
    context = FitContext(request=_fit_request(), services=services)
    build_fit_pipeline().run(context)
    expected = context.evaluation
    assert expected is not None

    # A fresh cache, so the resumable run genuinely re-derives resume.parse
    # and jd.analyze through the tape rather than hitting the agent-level
    # cache the direct run above just populated.
    get_cache_store().clear_all()

    result = _drive(resumable.start_fit(_fit_request(), _fresh_services()))
    actual = result.context.evaluation

    assert actual is not None
    assert actual.model_dump() == expected.model_dump()


def test_completed_step_is_never_recalled(monkeypatch):
    """Once a step is marked complete, no later attempt asks for its call again.

    `understand_inputs` (steps.py) fires the resume-parse and JD-analysis
    calls concurrently in a thread pool. On the very first attempt both tapes
    are empty, so *both* threads render a prepared task before the step as a
    whole raises `NeedsCompletion` -- only the one `Pipeline.run` actually
    surfaces (whichever `.result()` is checked first, deterministically:
    `understand_inputs` always checks the resume-parse future before the
    JD-analysis one) gets answered and returned to the caller; the other's
    rendering is simply discarded. That is one wasted (network-free, uncosted
    -- `prepare_task` never calls a provider) render on the very first
    attempt, not a re-ask of a completed step: once a task *is* answered
    (present in the tape), this test's own counts prove no attempt renders it
    again. `fit.evaluate` has no such concurrency and is asked exactly once.
    """
    get_cache_store().clear_all()
    counts: Dict[str, int] = {}
    real_prepare = resumable.prepare_task

    def _counting_prepare(task_id: str, **variables: Any):
        counts[task_id] = counts.get(task_id, 0) + 1
        return real_prepare(task_id, **variables)

    monkeypatch.setattr(resumable, "prepare_task", _counting_prepare)

    result = _drive(resumable.start_fit(_fit_request(), _fresh_services()))

    assert isinstance(result, resumable.Finished)
    # resume.parse and fit.evaluate are never concurrent with another
    # unanswered call, so each is rendered exactly once. jd.analyze races
    # resume.parse only on the first attempt (see docstring); once it has an
    # answer, nothing asks for it a third time.
    assert counts == {"resume.parse": 1, "jd.analyze": 2, "fit.evaluate": 1}


def test_cross_process_resume_rehydrates_from_storage_alone():
    """Nothing from the suspending attempt survives in memory; a fresh process resumes from `run_id` alone."""
    get_cache_store().clear_all()

    started = resumable.start_fit(_fit_request(), _fresh_services())
    assert isinstance(started, resumable.Suspended)
    run_id = started.run_id

    # Simulate the process dying here: drop every reference this module holds
    # to the suspended attempt. Only `run_id` (a plain string, as if read back
    # from a URL or a job queue) survives.
    del started
    import gc

    gc.collect()

    # "A fresh process" resuming: read the row straight from storage, with no
    # help from anything computed above.
    row = resumable.get_run(run_id)
    assert row is not None
    assert row["status"] == "awaiting_completion"
    pending_task = row["pending_task"]

    result = resumable.resume(
        run_id, pending_task["prepare_token"], _text_for(pending_task["task_id"]), _fresh_services()
    )
    result = _drive(result)
    assert isinstance(result, resumable.Finished)
    assert result.context.evaluation is not None
    assert result.context.evaluation.score == FIT_EVALUATE_JSON["fit_score"]


def test_resume_rejects_a_completion_for_the_wrong_run():
    get_cache_store().clear_all()

    run_a = resumable.start_fit(_fit_request(), _fresh_services())
    run_b = resumable.start_fit(_fit_request(), _fresh_services())
    assert isinstance(run_a, resumable.Suspended)
    assert isinstance(run_b, resumable.Suspended)
    assert run_a.run_id != run_b.run_id

    with pytest.raises(resumable.WrongRun):
        resumable.resume(
            run_a.run_id,
            run_b.prepared_task.prepare_token,
            _text_for(run_b.prepared_task.task_id),
            _fresh_services(),
        )

    # An unknown run_id is rejected too, distinctly.
    with pytest.raises(resumable.RunNotFound):
        resumable.resume("not-a-real-run-id", run_a.prepared_task.prepare_token, "{}", _fresh_services())


# --------------------------------------------------------------------------
# Tailor pipeline
# --------------------------------------------------------------------------


def test_tailor_pipeline_completes_via_suspend_resume():
    """The full tailor pipeline reaches a finished draft with every completion supplied externally.

    Asserts on the exact task ids the run asked the session for -- not merely
    that it finished -- so a step that silently degrades instead of
    suspending cannot hide behind a finished run.
    """
    get_cache_store().clear_all()

    requested: List[str] = []
    result = _drive(resumable.start_tailor(_tailor_request(), _fresh_services()), requested=requested)

    assert requested == [
        "resume.parse",
        "jd.analyze",
        "fit.evaluate",
        "tailor.medium",
        "resume.humanize",
    ]

    assert isinstance(result, resumable.Finished)
    context = result.context
    assert context.evaluation is not None
    assert context.evaluation.score == FIT_EVALUATE_JSON["fit_score"]

    # The draft came from the fed-back tailor completion, not a placeholder,
    # and then from the fed-back humanize completion -- not the un-humanized
    # draft a swallowed NeedsCompletion used to leave in place.
    assert context.tailored_resume
    assert "Example Corp" in context.tailored_resume
    assert context.tailored_resume.strip() == HUMANIZED_RESUME_TEXT.strip()

    assert context.validation is not None

    row = resumable.get_run(result.run_id)
    assert row["status"] == "completed"


# --------------------------------------------------------------------------
# Suspension vs. failure: the agents that catch a bare `Exception`
# around their `run_task` call (`ResumeHumanizerAgent.humanize`, `ResumeTailorAgent.strip_unverified_metrics`)
# each now re-raise `PipelineSuspended` ahead of that fallback. These are the
# regression guard for the fix staying narrow: a *genuine* provider error
# (a plain exception with no relation to session completions) must still
# degrade exactly as before -- the un-humanized draft,
# `None` -- and only `PipelineSuspended` specifically must be let through.
# --------------------------------------------------------------------------


class _RaisingLLMService:
    """A minimal `services.llm_service` stand-in whose `run_task` always raises `error`."""

    def __init__(self, error: Exception):
        self._error = error

    def run_task(self, task_id: str, **variables: Any) -> Any:
        raise self._error


def test_humanizer_falls_back_on_a_genuine_provider_error_but_propagates_a_suspension():
    agent = ResumeHumanizerAgent(_RaisingLLMService(RuntimeError("provider unreachable")))
    assert agent.humanize(RESUME_TEXT, TAILORED_RESUME_TEXT) == TAILORED_RESUME_TEXT

    suspending_agent = ResumeHumanizerAgent(
        _RaisingLLMService(PipelineSuspended("waiting on resume.humanize", step="humanize"))
    )
    with pytest.raises(PipelineSuspended):
        suspending_agent.humanize(RESUME_TEXT, TAILORED_RESUME_TEXT)


def test_tailor_agent_strip_metrics_falls_back_on_a_genuine_provider_error_but_propagates_a_suspension():
    agent = ResumeTailorAgent(_RaisingLLMService(RuntimeError("provider unreachable")))
    assert agent.strip_unverified_metrics(TAILORED_RESUME_TEXT, ["99.9% uptime"]) is None

    suspending_agent = ResumeTailorAgent(
        _RaisingLLMService(PipelineSuspended("waiting on quality.strip_metrics", step="enforce_grounding"))
    )
    with pytest.raises(PipelineSuspended):
        suspending_agent.strip_unverified_metrics(TAILORED_RESUME_TEXT, ["99.9% uptime"])


# --------------------------------------------------------------------------
# Context serialization: explicit round-trips for the three pydantic fields
# the design calls for, plus the whole-context helpers built on them.
# --------------------------------------------------------------------------


def test_fit_context_round_trips_through_json():
    """The whole-context helper: a JSON round-trip (as `pipeline_runs` stores it), not just an object copy."""
    services = _fresh_services()
    context = FitContext(
        request=_fit_request(),
        services=services,
        resume_text=RESUME_TEXT,
        parsed_resume=ParsedResume(all_skills=["Python"], raw_text=RESUME_TEXT),
        analyzed_jd=AnalyzedJD(job_title="Senior Backend Engineer", raw_text=JD_TEXT),
        evaluation=FitEvaluation(score=7, should_apply=True, confidence=0.7),
    )
    payload = json.loads(json.dumps(cs.fit_context_to_dict(context)))
    restored = cs.fit_context_from_dict(payload, services=services)

    assert restored.request == context.request
    assert restored.resume_text == context.resume_text
    assert restored.parsed_resume == context.parsed_resume
    assert restored.analyzed_jd == context.analyzed_jd
    assert restored.evaluation == context.evaluation
    assert restored.services is services
