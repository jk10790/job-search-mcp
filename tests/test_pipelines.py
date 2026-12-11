"""The pipeline engine and the two pipelines built on it.

These pin ordering, no duplicate derivation, and that an optional step failing
degrades the run instead of losing the work.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import Mock

import pytest

from job_search_mcp.llm.pipeline import Pipeline, PipelineError, PipelineSuspended, Step
from job_search_mcp.models.agent_models import ResumeValidation
from job_search_mcp.models.resume import FitEvaluation
from job_search_mcp.pipelines.context import (
    FitContext,
    FitRequest,
    PipelineServices,
    TailorContext,
    TailorRequest,
)
from job_search_mcp.pipelines.definitions import build_fit_pipeline, build_tailor_pipeline


# ---------------------------------------------------------------- engine


@dataclass
class _Ctx:
    a: Optional[str] = None
    b: Optional[str] = None
    c: Optional[str] = None


def _record(run, name):
    return next((record for record in run.steps if record.name == name), None)


def test_steps_run_in_order_and_pass_values_forward():
    pipeline = Pipeline(
        "demo",
        [
            Step("first", lambda c: {"a": "A"}, produces=("a",)),
            Step("second", lambda c: {"b": c.a + "B"}, requires=("a",), produces=("b",)),
        ],
    )
    context = _Ctx()
    run = pipeline.run(context)

    assert context.b == "AB"
    assert [(r.name, r.status) for r in run.steps] == [("first", "completed"), ("second", "completed")]


def test_a_step_missing_its_input_fails_the_run():
    """The guarantee that lets steps stop defensively re-deriving their inputs."""
    pipeline = Pipeline("demo", [Step("needs_a", lambda c: {"b": "B"}, requires=("a",), produces=("b",))])

    with pytest.raises(PipelineError) as excinfo:
        pipeline.run(_Ctx())

    assert "not available" in str(excinfo.value)
    assert excinfo.value.step == "needs_a"


def test_an_optional_step_that_fails_does_not_lose_the_run():
    """An *ordinary* exception in an optional step degrades and the run continues.

    Contrast `test_an_optional_step_that_suspends_stops_the_run_instead_of_degrading`
    below: only a genuine failure gets this treatment. `PipelineSuspended`
    does not, regardless of `optional`.
    """
    pipeline = Pipeline(
        "demo",
        [
            Step("first", lambda c: {"a": "A"}, produces=("a",)),
            Step("flaky", _boom, requires=("a",), optional=True),
            Step("last", lambda c: {"c": "C"}, produces=("c",)),
        ],
    )
    context = _Ctx()
    run = pipeline.run(context)

    assert context.c == "C"
    assert _record(run, "flaky").status == "failed"
    assert _record(run, "last").status == "completed"


def test_an_optional_step_that_suspends_stops_the_run_instead_of_degrading():
    """`PipelineSuspended` means "waiting", not "failed" -- `optional` never applies to it.

    An `optional` step tolerates a genuine failure by degrading and letting
    the run continue (the test above). A suspension is a different thing
    entirely: the run is not finished and has not failed, so an optional step
    must not silently swallow it and report success having invented whatever
    it was waiting on. This is the property review found missing --
    `score_ats`/`humanize` (both optional, in the real tailor pipeline) were
    swallowing a session's `NeedsCompletion` exactly this way.
    """

    def _suspend(_context):
        raise PipelineSuspended("waiting on something external", step="flaky")

    pipeline = Pipeline(
        "demo",
        [
            Step("first", lambda c: {"a": "A"}, produces=("a",)),
            Step("flaky", _suspend, requires=("a",), optional=True),
            Step("last", lambda c: {"c": "C"}, produces=("c",)),
        ],
    )
    context = _Ctx()

    with pytest.raises(PipelineSuspended):
        pipeline.run(context)

    # Not "last" -- the run stopped at the suspended step and never continued
    # past it, unlike the genuine-failure case above.
    assert context.c is None


def test_an_optional_step_that_suspends_logs_as_suspended_not_as_a_failure(monkeypatch):
    """A normal suspension must not read as a broken run in the logs.

    `Pipeline.run` raises before it can return its `PipelineRun` (the
    suspending step is, deliberately, never given a chance to finish), so the
    step's `StepRecord` can't be inspected from outside afterward -- this
    checks the same distinction the way an operator watching logs would:
    `logger.error("Pipeline step failed: ...")` must not fire, and the
    suspend-specific info line must.
    """
    from job_search_mcp.llm import pipeline as pipeline_module

    errors: List[str] = []
    infos: List[str] = []
    monkeypatch.setattr(pipeline_module.logger, "error", lambda msg, **kw: errors.append(msg))
    monkeypatch.setattr(pipeline_module.logger, "info", lambda msg, **kw: infos.append(msg))

    def _suspend(_context):
        raise PipelineSuspended("waiting", step="flaky")

    pipeline = Pipeline("demo", [Step("flaky", _suspend, optional=True)])

    with pytest.raises(PipelineSuspended):
        pipeline.run(_Ctx())

    assert not any("failed" in message.lower() for message in errors)
    assert any("suspended" in message.lower() for message in infos)


def test_a_step_that_does_not_produce_what_it_declared_fails():
    pipeline = Pipeline("demo", [Step("liar", lambda c: {}, produces=("a",))])

    with pytest.raises(PipelineError) as excinfo:
        pipeline.run(_Ctx())

    assert "produced nothing" in str(excinfo.value)


def test_only_runs_the_named_steps():
    pipeline = Pipeline(
        "demo",
        [
            Step("first", lambda c: {"a": "A"}, produces=("a",)),
            Step("second", lambda c: {"b": "B"}, produces=("b",)),
        ],
    )
    context = _Ctx(a="seeded")
    run = pipeline.run(context, only=("second",))

    assert context.b == "B"
    assert _record(run, "first").status == "skipped"


def _boom(_context):
    raise RuntimeError("nope")


# ---------------------------------------------------------------- pipelines


def _services(**overrides) -> PipelineServices:
    services = PipelineServices(llm_service=Mock())
    services._agents.update(overrides)
    return services


def _parsed_resume(**kwargs) -> Mock:
    resume = Mock()
    resume.all_skills = kwargs.get("skills", ["Python", "AWS"])
    resume.raw_text = "Jane Doe\nSenior Engineer\nBuilt services in Python on AWS."
    resume.job_titles = ["Senior Engineer"]
    resume.total_years_experience = 7
    resume.education = []
    return resume


def _analyzed_jd() -> SimpleNamespace:
    return SimpleNamespace(
        required_skills=["Python"],
        preferred_skills=["Kubernetes"],
        technologies_needed=["Python"],
        required_experience_years=5,
        raw_text="We need a Python engineer.",
        company="Acme",
        job_title="Backend Engineer",
        key_responsibilities=[],
        must_haves=[],
        must_have_audit=None,
    )


def _evaluation(score: int = 8) -> FitEvaluation:
    return FitEvaluation(
        score=score,
        should_apply=score >= 6,
        confidence=0.9,
        matching_areas=["Python"],
        missing_areas=[],
        recommendations=[],
        reasoning="",
    )


def test_fit_pipeline_parses_and_judges_once(monkeypatch):
    parser, analyzer, evaluator = Mock(), Mock(), Mock()
    parser.parse.return_value = _parsed_resume()
    analyzer.analyze.return_value = _analyzed_jd()
    evaluator.evaluate_fit.return_value = _evaluation()

    services = _services(resume_parser=parser, jd_analyzer=analyzer, fit_evaluator=evaluator)
    context = FitContext(
        request=FitRequest(jd_text="We need a Python engineer.", resume_text="Jane Doe\nEngineer"),
        services=services,
    )

    run = build_fit_pipeline().run(context)

    assert context.evaluation.score == 8
    # Exactly one of each: the pipeline guarantees ordering, so nothing re-derives.
    assert parser.parse.call_count == 1
    assert analyzer.analyze.call_count == 1
    assert evaluator.evaluate_fit.call_count == 1
    assert all(record.status != "failed" for record in run.steps)


def test_fit_pipeline_uses_the_supplied_resume_text():
    parser, analyzer, evaluator = Mock(), Mock(), Mock()
    parser.parse.return_value = _parsed_resume()
    analyzer.analyze.return_value = _analyzed_jd()
    evaluator.evaluate_fit.return_value = _evaluation()

    services = _services(resume_parser=parser, jd_analyzer=analyzer, fit_evaluator=evaluator)
    context = FitContext(
        request=FitRequest(jd_text="JD text here", resume_text="Jane Doe\nEngineer"),
        services=services,
    )

    build_fit_pipeline().run(context)

    assert context.resume_text == "Jane Doe\nEngineer"


def test_tailor_pipeline_resumes_from_an_existing_evaluation(monkeypatch):
    """Approving a brief then tailoring must not re-parse or re-judge."""
    parser, analyzer, evaluator = Mock(), Mock(), Mock()
    tailor, humanizer = Mock(), Mock()
    tailor.tailor.return_value = "TAILORED RESUME BODY"
    humanizer.humanize.return_value = "HUMANISED RESUME BODY"

    services = _services(
        resume_parser=parser,
        jd_analyzer=analyzer,
        fit_evaluator=evaluator,
        resume_tailor=tailor,
        humanizer=humanizer,
    )
    context = TailorContext(
        request=TailorRequest(jd_text="JD", resume_text="ORIGINAL", company="Acme"),
        services=services,
        parsed_resume=_parsed_resume(),
        analyzed_jd=_analyzed_jd(),
        evaluation=_evaluation(),
        resume_text="ORIGINAL RESUME TEXT",
        original_resume_text="ORIGINAL RESUME TEXT",
    )

    monkeypatch.setattr(
        "job_search_mcp.utils.agent_cache.AgentCache.get_tailored_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "job_search_mcp.utils.agent_cache.AgentCache.set_tailored_result", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "job_search_mcp.validation.validate_tailored_resume",
        lambda **k: ResumeValidation(quality_score=90, is_valid=True, issues=[]),
    )

    from job_search_mcp.pipelines.definitions import TAILOR_ONLY_STEPS

    run = build_tailor_pipeline().run(context, only=TAILOR_ONLY_STEPS)

    assert parser.parse.call_count == 0
    assert analyzer.analyze.call_count == 0
    assert evaluator.evaluate_fit.call_count == 0
    assert context.tailored_resume == "HUMANISED RESUME BODY"
    assert all(record.status != "failed" for record in run.steps)


def test_a_step_failure_carries_the_cause_s_error_code():
    from job_search_mcp.storage.resume_store import ResumeUnavailable

    def _no_resume(_context):
        raise ResumeUnavailable("save a resume first")

    pipeline = Pipeline("demo", [Step("load_resume", _no_resume, produces=("a",))])

    with pytest.raises(PipelineError) as excinfo:
        pipeline.run(_Ctx())

    assert excinfo.value.code == "no_resume"
    assert excinfo.value.step == "load_resume"


def test_unverified_metrics_are_removed_not_merely_reported():
    """Detection without removal ships the fabrication.

    An earlier version flagged invented figures and handed the user the draft
    with them still in it; on a real resume that produced "99.9% uptime" and
    "sub-200ms p95 latency" against a resume containing neither.
    """
    from job_search_mcp.models.agent_models import ResumeValidation
    from job_search_mcp.pipelines import steps

    tailor = Mock()
    tailor.strip_unverified_metrics.return_value = "CLEANED DRAFT"
    services = _services(resume_tailor=tailor)

    dirty = ResumeValidation(
        quality_score=55,
        is_valid=False,
        issues=[],
        metric_provenance={"flagged": ["99.9%", "200ms"]},
    )
    context = TailorContext(
        request=TailorRequest(jd_text="JD", resume_text="ORIGINAL"),
        services=services,
        tailored_resume="DRAFT claiming 99.9% uptime and 200ms latency",
        original_resume_text="ORIGINAL",
        validation=dirty,
    )

    produced = steps.enforce_grounding(context)

    tailor.strip_unverified_metrics.assert_called_once()
    assert tailor.strip_unverified_metrics.call_args[0][1] == ["99.9%", "200ms"]
    assert produced["tailored_resume"] == "CLEANED DRAFT"


def test_a_clean_draft_costs_nothing_to_ground():
    from job_search_mcp.models.agent_models import ResumeValidation
    from job_search_mcp.pipelines import steps

    tailor = Mock()
    services = _services(resume_tailor=tailor)
    context = TailorContext(
        request=TailorRequest(jd_text="JD", resume_text="ORIGINAL"),
        services=services,
        tailored_resume="CLEAN DRAFT",
        original_resume_text="ORIGINAL",
        validation=ResumeValidation(
            quality_score=100, is_valid=True, issues=[], metric_provenance={"flagged": []}
        ),
    )

    assert steps.enforce_grounding(context) == {}
    tailor.strip_unverified_metrics.assert_not_called()


def test_every_step_s_deferred_imports_resolve():
    """Steps import lazily, so a wrong module path only surfaces when it runs.

    A wrong module path would otherwise only surface when that step runs.
    """
    import ast
    import importlib
    import inspect

    from job_search_mcp.pipelines import steps as steps_module

    source = inspect.getsource(steps_module)
    tree = ast.parse(source)
    failures = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        # level 1 is the package holding steps.py, level 2 its parent.
        package = {1: "job_search_mcp.pipelines", 2: "job_search_mcp"}.get(node.level)
        if package is None:
            continue
        module = f"{package}.{node.module}" if node.module else package
        try:
            imported = importlib.import_module(module)
        except Exception as e:
            failures.append(f"{module}: {e}")
            continue
        for alias in node.names:
            if not hasattr(imported, alias.name):
                failures.append(f"{module} has no {alias.name!r}")

    assert not failures, "unresolvable step imports: " + "; ".join(failures)


