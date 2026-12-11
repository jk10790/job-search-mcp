"""Suspending a pipeline for a completion the caller's own session supplies,
and resuming it once that completion is in hand.

`job_search_mcp/llm/session_executor.py` solved this for one task call:
`prepare_task` renders a prompt and stops; `accept_completion` validates the
session's answer against it. The fit and tailor pipelines make several such
calls across several steps, and the session cannot block mid-tool-call waiting
for itself to answer -- there is no server-initiated completion here (see that
module's docstring). So a pipeline run has to be able to stop entirely,
persist, and pick back up later -- possibly in a different process.

The engine (`job_search_mcp/llm/pipeline.py`) already has the mechanism this
needs: `Pipeline.run(context, only=...)` runs a named subset of steps against
a context whose earlier fields are already populated. This module never runs
a step partway and picks it back up mid-step -- that would mean the engine
tracking progress *inside* a step function it treats as opaque. Instead:

1. Run with `only=` every step not yet marked complete. A step whose agent
   calls `services.llm_service.run_task(...)` gets a tape-backed stand-in
   (`_TapeLLMService`) instead of a real provider. A call the tape has an
   answer for returns it immediately; a call it doesn't raises
   `NeedsCompletion`, carrying the `PreparedTask` the session must answer.
2. `NeedsCompletion` stops the run. Whatever steps *before* the one that
   raised did complete in this attempt join `completed_steps`; the context as
   it stands (their output already applied by `Pipeline.run`) is what gets
   persisted -- "resume-from-step, not mid-step continuation" (the design choice here). The step that raised is retried from its own start next time.
3. The session answers. `resume()` rehydrates a context from nothing but the
   stored row (proving a fresh process can pick this up), appends the
   completion to the run's tape, and repeats step 1 with the tape one entry
   longer -- so calls already answered replay instantly and the run advances
   to wherever the *next* unanswered call is, however many steps that spans.

What's persisted is kept small: the context (via `context_serialization.py`, never `services`),
the ordered list of step names that have fully completed, the tape of
recorded completions, and the one pending `PreparedTask` -- not a copy of the
engine's own bookkeeping.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ..llm.pipeline import Pipeline, PipelineError, PipelineSuspended
from ..llm.session_executor import CompletionInvalid, PreparedTask, accept_completion, prepare_task
from ..storage import user_store
from ..utils.logger import logger
from ..validation import requirements
from .context import FitContext, FitRequest, PipelineServices, TailorContext, TailorRequest
from .context_serialization import (
    fit_context_from_dict,
    fit_context_to_dict,
    tailor_context_from_dict,
    tailor_context_to_dict,
)
from .definitions import build_fit_pipeline, build_tailor_pipeline

__all__ = [
    "NeedsCompletion",
    "RunNotFound",
    "WrongRun",
    "Suspended",
    "Finished",
    "start_fit",
    "start_tailor",
    "start_tailor_preview",
    "TAILOR_PREVIEW_STEPS",
    "resume",
    "get_run",
]


class NeedsCompletion(PipelineSuspended):
    """A step's tape has no recorded answer for this call; the session must supply one.

    Subclasses the engine's own `PipelineSuspended`, not the session-agnostic
    `pipeline.py` itself knowing anything about it -- `Pipeline.run` re-raises
    a `PipelineSuspended` it catches unchanged, ahead of its `optional`
    handling and without logging it as a failure, so this exception (and the
    `PreparedTask` it carries) reaches this module's `try/except` intact
    instead of being either flattened into a generic `PipelineError` or
    silently swallowed by an optional step tolerating what it thinks is a
    failure.
    """

    def __init__(self, prepared_task: PreparedTask, *, step: str, call_index: int):
        super().__init__(
            f"step '{step}' needs a completion for task '{prepared_task.task_id}' "
            f"(call #{call_index + 1} of that task within this attempt)",
            step=step,
            code="needs_completion",
        )
        self.prepared_task = prepared_task
        self.call_index = call_index


class RunNotFound(LookupError):
    """No `pipeline_runs` row exists for the given run_id."""


class WrongRun(ValueError):
    """A completion's `prepare_token` does not match this run's pending task.

    Guards against a completion minted for one run (or one attempt of a run)
    being recorded against another -- e.g. two roles evaluated concurrently,
    with the session's answers crossed.
    """


@dataclass(frozen=True)
class Suspended:
    """A run paused, waiting on the session to answer `prepared_task`."""

    run_id: str
    prepared_task: PreparedTask


@dataclass(frozen=True)
class Finished:
    """A run that reached the end of its pipeline.

    `context` is the fully populated `FitContext`/`TailorContext` -- callers
    read `context.evaluation`, `context.tailored_resume`, etc. from it exactly
    as they would from a non-resumable `ResumeOrchestrator` run.
    """

    run_id: str
    context: Any


RunResult = Union[Suspended, Finished]


class _TapeLLMService:
    """Stands in for `PipelineServices.llm_service` during a resumable attempt.

    Every agent in `job_search_mcp/agents/*`
    calls exactly one method on the llm_service it's given:
    `run_task(task_id, **variables)`. This presents that same surface, backed
    by a recorded tape instead of a provider -- `run_task` never calls a real
    provider and makes no network call; the only thing it can do besides
    return a tape hit is call `prepare_task` (also network-free, see
    `session_executor.py`) to build the prompt the session must answer.

    Calls are matched by `(task_id, Nth occurrence of that task_id in this
    attempt)`, not by a single run-wide sequence counter. `understand_inputs`
    (steps.py) runs the resume parse and JD analysis concurrently in a thread
    pool, so which of two *different* task_ids is actually invoked first is
    not guaranteed run to run -- but the same task_id is never called twice
    concurrently within one step's execution, so per-task_id occurrence
    counting keeps replay correct regardless of thread interleaving, with no
    dependence on wall-clock call order.
    """

    def __init__(self, tape: List[Dict[str, Any]]):
        self._tape = tape
        self._counts: Dict[str, int] = {}
        self._lock = threading.Lock()
        # Set by the pipeline's `progress` callback just before each step
        # runs (Pipeline.run calls it synchronously, single-threaded, before
        # a step's own body -- and possibly its own worker threads -- start),
        # so a NeedsCompletion raised from inside a step's threads still
        # names the right step.
        self.current_step: str = ""

    def run_task(self, task_id: str, **variables: Any) -> Any:
        with self._lock:
            occurrence = self._counts.get(task_id, 0)
            self._counts[task_id] = occurrence + 1
        matches = [entry for entry in self._tape if entry.get("task_id") == task_id]
        if occurrence < len(matches):
            return matches[occurrence]["result"]
        prepared = prepare_task(task_id, **variables)
        raise NeedsCompletion(prepared, step=self.current_step, call_index=occurrence)


# `tailor_dry_run`: the steps a
# preview run actually executes, in `build_tailor_pipeline()`'s own declared
# order. This is exactly `tailor_resume`'s own `requires=("parsed_resume",
# "analyzed_jd", "evaluation")`, worked backwards to the steps that produce
# them, plus `tailor_resume` itself -- nothing more.
#
# Deliberately excludes `build_strategy`, even though it sits between
# `evaluate_fit` and `tailor_resume` in the full pipeline: it is not one of
# `tailor_resume`'s declared dependencies (a fresh `TailorContext.strategy_brief`
# is `None`, and `ResumeTailorAgent.tailor` already treats `strategy_brief=None`
# as "no brief" -- that is exactly what tailoring did before a strategy step
# existed), and unlike every other step here it is NOT read-only: it
# unconditionally calls `StrategyBriefService.persist_brief` plus
# `link_discovered_role_strategy_brief_for_user`/`add_job_strategy_event_for_user`
# the moment a run reaches it. A dry run that writes a strategy brief is not a
# dry run, so this list is the only thing standing between "a preview" and
# "tailor_start with extra steps" -- keep it exactly this set.
#
# Also excludes `humanize`/`score_ats`/`validate`/`enforce_grounding`/
# `build_review`: nothing about "is this worth tailoring" needs a scored,
# humanized, re-validated draft, and each one is another completion the
# session would have to answer for a result that gets thrown away.
TAILOR_PREVIEW_STEPS: Tuple[str, ...] = (
    "load_resume",
    "understand_inputs",
    "evaluate_fit",
    "tailor_resume",
)


def _build_tailor_preview_pipeline() -> Pipeline:
    """`build_tailor_pipeline()`, restricted to `TAILOR_PREVIEW_STEPS`.

    Reuses the exact `Step` objects `build_tailor_pipeline()` declares -- same
    functions, same `requires`/`produces`, same relative order -- so the steps
    this keeps can never drift from what the real tailor pipeline does for
    them; this only ever removes steps the kept ones do not actually depend
    on (see `TAILOR_PREVIEW_STEPS`'s own comment for why each exclusion is
    safe). Named `"tailor_preview"` -- distinct from `"tailor_resume"` -- so
    `pipeline_runs.pipeline` records which shape of run a row is, the exact
    same way `"evaluate_fit"` and `"tailor_resume"` already do.
    """
    full = build_tailor_pipeline()
    wanted = set(TAILOR_PREVIEW_STEPS)
    pipeline = Pipeline("tailor_preview", [step for step in full.steps if step.name in wanted])
    pipeline.seeds = full.seeds
    return pipeline


_PIPELINE_BUILDERS: Dict[str, Callable[[], Pipeline]] = {
    "evaluate_fit": build_fit_pipeline,
    "tailor_resume": build_tailor_pipeline,
    "tailor_preview": _build_tailor_preview_pipeline,
}

_CONTEXT_TO_DICT: Dict[str, Callable[[Any], Dict[str, Any]]] = {
    "evaluate_fit": fit_context_to_dict,
    "tailor_resume": tailor_context_to_dict,
    "tailor_preview": tailor_context_to_dict,
}
_CONTEXT_FROM_DICT: Dict[str, Callable[..., Any]] = {
    "evaluate_fit": fit_context_from_dict,
    "tailor_resume": tailor_context_from_dict,
    "tailor_preview": tailor_context_from_dict,
}


def _new_context(pipeline_name: str, request: Any, services: PipelineServices) -> Any:
    if pipeline_name == "evaluate_fit":
        return FitContext(request=request, services=services)
    if pipeline_name in ("tailor_resume", "tailor_preview"):
        return TailorContext(request=request, services=services)
    raise ValueError(f"Unknown resumable pipeline: {pipeline_name!r}")


def _wrap_services(services: PipelineServices, tape: List[Dict[str, Any]]) -> Tuple[PipelineServices, _TapeLLMService]:
    """A fresh `PipelineServices` whose `llm_service` is tape-backed.

    Built fresh (never mutating the caller's `services`) and *before* any
    agent is constructed, because `PipelineServices.agent()` memoises agents
    with whatever `llm_service` was current at construction time -- swapping
    it afterward would leave already-built agents pointing at the old one.
    """
    tape_service = _TapeLLMService(tape=tape)
    return PipelineServices(llm_service=tape_service), tape_service


def _attempt(
    pipeline_name: str,
    context: Any,
    completed: List[str],
    tape_service: _TapeLLMService,
) -> Tuple[List[str], Optional[NeedsCompletion]]:
    """Run every step not yet in `completed`, stopping at the first `NeedsCompletion`.

    Returns the updated `completed` list and, if the run paused, the
    `NeedsCompletion` it paused on. Any other failure is left to propagate --
    it is a real pipeline failure, not something suspend/resume can fix.
    """
    pipeline = _PIPELINE_BUILDERS[pipeline_name]()
    all_steps = [step.name for step in pipeline.steps]
    remaining = [name for name in all_steps if name not in completed]

    def _progress(name: str) -> None:
        tape_service.current_step = name

    try:
        pipeline.run(context, only=remaining, progress=_progress)
    except NeedsCompletion as needs:
        # `Pipeline.run` re-raises a suspension untouched, and no agent wraps
        # one, so the exception that reaches here is the NeedsCompletion itself.
        idx = remaining.index(needs.step) if needs.step in remaining else 0
        return completed + remaining[:idx], needs

    return completed + remaining, None


def _persist_progress(
    run_id: str,
    pipeline_name: str,
    context: Any,
    completed: List[str],
    tape: List[Dict[str, Any]],
    needs: Optional[NeedsCompletion],
    *,
    create: bool,
    user_id: Optional[int] = None,
) -> RunResult:
    to_dict = _CONTEXT_TO_DICT[pipeline_name]
    status = "completed" if needs is None else "awaiting_completion"
    pending_task = None if needs is None else needs.prepared_task.to_dict()

    if create:
        user_store.create_pipeline_run(
            run_id,
            pipeline_name,
            user_id=user_id,
            context=to_dict(context),
            completed_steps=completed,
            tape=tape,
            pending_task=pending_task,
            status=status,
        )
    else:
        user_store.update_pipeline_run(
            run_id,
            status=status,
            context=to_dict(context),
            completed_steps=completed,
            tape=tape,
            pending_task=pending_task,
        )

    if needs is None:
        logger.info("Pipeline run complete", run_id=run_id, pipeline=pipeline_name)
        return Finished(run_id=run_id, context=context)
    logger.info(
        "Pipeline run suspended",
        run_id=run_id,
        pipeline=pipeline_name,
        task_id=needs.prepared_task.task_id,
    )
    return Suspended(run_id=run_id, prepared_task=needs.prepared_task)


def _start(pipeline_name: str, request: Any, services: PipelineServices, *, user_id: Optional[int]) -> RunResult:
    run_id = str(uuid.uuid4())
    context = _new_context(pipeline_name, request, services)
    wrapped_services, tape_service = _wrap_services(services, tape=[])
    context.services = wrapped_services

    try:
        completed, needs = _attempt(pipeline_name, context, [], tape_service)
    except PipelineError as exc:
        user_store.create_pipeline_run(
            run_id,
            pipeline_name,
            user_id=user_id,
            context=_CONTEXT_TO_DICT[pipeline_name](context),
            completed_steps=[],
            tape=[],
            pending_task=None,
            status="failed",
        )
        user_store.update_pipeline_run(run_id, error=str(exc))
        raise

    return _persist_progress(run_id, pipeline_name, context, completed, [], needs, create=True, user_id=user_id)


def start_fit(request: FitRequest, services: PipelineServices, *, user_id: Optional[int] = None) -> RunResult:
    """Begin a resumable evaluate-fit run.

    `services.llm_service` is used only to build `PreparedTask`s
    (`prepare_task`); it is never invoked for a real completion. Every field
    on the resulting context is what `evaluate_fit(FitRequest)` on
    `ResumeOrchestrator` would have produced, once the run reaches `Finished`.
    """
    return _start("evaluate_fit", request, services, user_id=user_id)


def start_tailor(request: TailorRequest, services: PipelineServices, *, user_id: Optional[int] = None) -> RunResult:
    """Begin a resumable tailor-resume run (the full pipeline, including the fit steps it shares with `evaluate_fit`)."""
    return _start("tailor_resume", request, services, user_id=user_id)


def start_tailor_preview(request: TailorRequest, services: PipelineServices, *, user_id: Optional[int] = None) -> RunResult:
    """Begin a resumable run restricted to `TAILOR_PREVIEW_STEPS` -- a real rewrite, with no strategy brief and no writes.

    For `tailor_dry_run` : the
    caller wants to know what tailoring would actually change without
    persisting anything. `start_tailor` cannot answer that -- `build_strategy`
    sits, unskippable, between `evaluate_fit` and `tailor_resume` in the full
    pipeline and writes a strategy brief the moment it runs (see
    `TAILOR_PREVIEW_STEPS`'s own comment). This instead drives
    `_build_tailor_preview_pipeline()`'s reduced step list through the
    identical suspend/resume machinery `start_tailor` uses -- same tape, same
    `NeedsCompletion` suspension, same `pipeline_runs` bookkeeping row (that
    row is this module's own progress-tracking, not a domain write the caller
    can observe, exactly as it is for `start_fit`/`start_tailor`). The
    eventual `Finished.context.tailored_resume` is a genuine
    `ResumeTailorAgent.tailor()` result, built from the same session-supplied
    `resume.parse`/`jd.analyze`/`fit.evaluate`/`tailor.<intensity>` completions
    `start_tailor` would ask for -- just with `context.strategy_brief` left
    `None` and nothing run after `tailor_resume`.
    """
    return _start("tailor_preview", request, services, user_id=user_id)


def _check_answer(run_id: str, task_id: Optional[str], result: Any, row: Dict[str, Any]) -> None:
    """Reject a session answer that drops or invents a must-have; strictness lives only on this path."""
    context = row.get("context") or {}
    fields = context.get("fields") or {}
    if task_id == "jd.analyze" and isinstance(result, dict):
        posting = (context.get("request") or {}).get("jd_text") or ""
        check = requirements.check_must_haves(posting, result.get("must_haves"))
        if check.problems:
            raise CompletionInvalid(requirements.rejection_message(check, coverage=False))
        tries = int(fields.get("coverage_rejections") or 0)
        if (check.uncovered or check.empty) and tries < requirements.MAX_COVERAGE_REJECTIONS:
            fields["coverage_rejections"] = tries + 1
            context["fields"] = fields
            user_store.update_pipeline_run(run_id, context=context)
            raise CompletionInvalid(requirements.rejection_message(check, coverage=True))
    elif task_id == "fit.evaluate" and isinstance(result, dict):
        must_haves = (fields.get("analyzed_jd") or {}).get("must_haves") or []
        _, problems = requirements.check_answers(must_haves, result.get("requirement_checks"), fields.get("resume_text") or "")
        if problems:
            raise CompletionInvalid(requirements.answers_message(problems, len(must_haves)))


def resume(run_id: str, prepare_token: str, completion_text: str, services: PipelineServices) -> RunResult:
    """Answer the pending completion for `run_id` and continue the run.

    Rehydrates the context from nothing but the stored `pipeline_runs` row --
    no in-memory state from the suspending attempt is read here, so this is
    exactly as safe to call from a brand-new process as from the one that
    suspended it. `services` is re-supplied by the caller, as it must be: it
    was never persisted.

    Raises `RunNotFound` for an unknown run_id, `WrongRun` when
    `prepare_token` does not match the run's own pending task (it may belong
    to a different run entirely), and `CompletionInvalid`
    (`session_executor.py`) when the token is malformed/expired or the
    completion doesn't satisfy the task's declared shape.
    """
    row = user_store.get_pipeline_run(run_id)
    if row is None:
        raise RunNotFound(f"No pipeline run {run_id!r}")
    if row["status"] != "awaiting_completion":
        raise ValueError(
            f"Pipeline run {run_id!r} is not awaiting a completion (status={row['status']!r})"
        )

    pending = row.get("pending_task") or {}
    if not pending or pending.get("prepare_token") != prepare_token:
        raise WrongRun(
            f"prepare_token does not match the pending completion for run {run_id!r}; "
            "it may belong to a different run (or a different attempt of this one)"
        )

    result = accept_completion(prepare_token, completion_text)
    # A rejection leaves the run and the token as they were: the same token answers the retry.
    _check_answer(run_id, pending.get("task_id"), result, row)

    pipeline_name = row["pipeline"]
    tape = list(row.get("tape") or [])
    tape.append({"task_id": pending.get("task_id"), "result": result})

    wrapped_services, tape_service = _wrap_services(services, tape=tape)
    context = _CONTEXT_FROM_DICT[pipeline_name](row["context"], services=wrapped_services)
    completed = list(row.get("completed_steps") or [])

    try:
        new_completed, needs = _attempt(pipeline_name, context, completed, tape_service)
    except PipelineError as exc:
        user_store.update_pipeline_run(
            run_id,
            status="failed",
            context=_CONTEXT_TO_DICT[pipeline_name](context),
            completed_steps=completed,
            tape=tape,
            pending_task=None,
            error=str(exc),
        )
        raise

    return _persist_progress(run_id, pipeline_name, context, new_completed, tape, needs, create=False)


def get_run(run_id: str) -> Optional[Dict[str, Any]]:
    """The raw stored row for `run_id`, or `None`. For status/debugging surfaces."""
    return user_store.get_pipeline_run(run_id)
