"""A small pipeline engine: ordered steps over a typed context.

The workflow this replaces was a single method branching on a `WorkflowStep`
enum, with every branch mutating one thirty-field result object. Because no
branch could rely on an earlier one having run, each re-derived its own inputs
("if not parsed_resume: parse now (late)"), and that defensive re-derivation was
where duplicate LLM calls came from.

Here a pipeline declares its steps once, in order. A step names what it needs
and what it produces, and the engine refuses to run one whose inputs are not
present -- so a step never re-derives, and adding a step cannot silently
introduce a second parse of the same document.

Steps are plain callables over a context object, so they stay unit-testable
without a running workflow.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, Iterable, List, Optional, Sequence, TypeVar

from ..utils.logger import logger

Context = TypeVar("Context")

# A step returns a mapping of context field -> value, or None when it only has
# side effects. Returning values (rather than mutating) is what lets the engine
# verify that a step produced what it declared.
StepResult = Optional[Dict[str, Any]]


class PipelineError(RuntimeError):
    """A pipeline could not be completed."""

    def __init__(self, message: str, *, step: str = "", code: str = "failed"):
        super().__init__(message)
        self.step = step
        self.code = code


class PipelineSuspended(PipelineError):
    """The run is not finished and has not failed -- it is waiting on something external.

    A step raises this to mean "come back to this once external state
    changes," never "something went wrong." That distinction matters to
    `Pipeline.run`'s own bookkeeping: the step's `StepRecord` is marked
    `suspended`, not `failed`; nothing is logged at error level for it; and it
    is re-raised even through a step declared `optional=True`, because
    `optional` is a statement about tolerating a *failure* in that step, and a
    suspension is not one -- silently degrading a suspended optional step
    would mean the run reports success having quietly invented the very
    thing it was waiting on.

    This class is deliberately empty of any opinion about *what* a run is
    waiting on -- a completion from a caller's own model session
    (`job_search_mcp.pipelines.resumable.NeedsCompletion`), a pending human
    approval, anything else a future caller invents. This module is the
    generic engine; it has no business knowing what a `PreparedTask` is.
    """


@dataclass(frozen=True)
class Step(Generic[Context]):
    """One unit of work in a pipeline."""

    name: str
    run: Callable[[Context], StepResult]
    requires: Sequence[str] = ()
    produces: Sequence[str] = ()
    # A step that may fail without failing the run. Used for enrichment whose
    # absence degrades the result rather than invalidating it.
    optional: bool = False

    def missing_inputs(self, context: Context) -> List[str]:
        return [name for name in self.requires if getattr(context, name, None) in (None, "", [], {})]


@dataclass
class StepRecord:
    """What one step did, for cost reporting and debugging."""

    name: str
    status: str  # completed | skipped | failed
    duration_ms: int = 0
    error: Optional[str] = None


@dataclass
class PipelineRun:
    """The outcome of running a pipeline."""

    steps: List[StepRecord] = field(default_factory=list)

class Pipeline(Generic[Context]):
    """An ordered, named sequence of steps."""

    def __init__(self, name: str, steps: Sequence[Step[Context]]):
        self.name = name
        self.steps: List[Step[Context]] = list(steps)
        self._assert_inputs_are_producible()

    def _assert_inputs_are_producible(self) -> None:
        """Fail at construction if a step needs something no earlier step makes.

        This is the guard that keeps ordering honest: a mis-ordered pipeline is a
        startup error, not a confusing empty prompt at request time. Fields the
        caller seeds are declared by `seeds`.
        """
        available = set(getattr(self, "seeds", ()) or ())
        for step in self.steps:
            unmet = [name for name in step.requires if name not in available]
            if unmet and not available:
                # No seed declaration: cannot verify, and guessing would produce
                # false alarms. Ordering is still enforced at run time.
                return
            if unmet:
                raise PipelineError(
                    f"Pipeline '{self.name}': step '{step.name}' requires "
                    f"{', '.join(unmet)}, which no earlier step produces",
                    step=step.name,
                )
            available.update(step.produces)

    def run(
        self,
        context: Context,
        *,
        only: Optional[Iterable[str]] = None,
        progress: Optional[Callable[[str], None]] = None,
    ) -> PipelineRun:
        """Execute the steps in order against `context`.

        """
        run = PipelineRun()
        selected = set(only) if only is not None else None

        for step in self.steps:
            if selected is not None and step.name not in selected:
                run.steps.append(StepRecord(name=step.name, status="skipped"))
                continue

            missing = step.missing_inputs(context)
            if missing:
                message = (
                    f"Step '{step.name}' cannot run: {', '.join(missing)} not available"
                )
                if step.optional:
                    logger.info("Pipeline step skipped", pipeline=self.name, step=step.name, missing=missing)
                    run.steps.append(StepRecord(name=step.name, status="skipped", error=message))
                    continue
                run.steps.append(StepRecord(name=step.name, status="failed", error=message))
                raise PipelineError(message, step=step.name, code="missing_input")

            if progress:
                progress(step.name)

            started = time.monotonic()
            try:
                produced = step.run(context) or {}
            except Exception as e:
                duration = int((time.monotonic() - started) * 1000)

                if isinstance(e, PipelineSuspended):
                    # Not a failure -- ahead of the `optional` check on
                    # purpose, and logged at info rather than error, so a
                    # step waiting on a session completion doesn't read as a
                    # broken run, and an optional step doesn't silently
                    # invent the thing it was waiting on.
                    run.steps.append(
                        StepRecord(name=step.name, status="suspended", duration_ms=duration, error=str(e))
                    )
                    logger.info(f"Pipeline step suspended: {step.name}", pipeline=self.name, reason=str(e))
                    raise

                run.steps.append(
                    StepRecord(name=step.name, status="failed", duration_ms=duration, error=str(e))
                )
                logger.error(f"Pipeline step failed: {step.name}", pipeline=self.name, error=str(e), exc_info=True)
                if step.optional:
                    continue
                if isinstance(e, PipelineError):
                    raise
                # Carry a cause's own error code, so a caller can still map
                # "no saved resume" onto its own code rather than a blanket failure.
                raise PipelineError(
                    str(e), step=step.name, code=str(getattr(e, "code", "") or "failed")
                ) from e

            duration = int((time.monotonic() - started) * 1000)

            for key, value in produced.items():
                setattr(context, key, value)

            unproduced = [name for name in step.produces if getattr(context, name, None) is None]
            if unproduced and not step.optional:
                message = f"Step '{step.name}' declared {', '.join(unproduced)} but produced nothing"
                run.steps.append(StepRecord(name=step.name, status="failed", duration_ms=duration, error=message))
                raise PipelineError(message, step=step.name)

            run.steps.append(StepRecord(name=step.name, status="completed", duration_ms=duration))
            logger.info(
                "Pipeline step complete",
                pipeline=self.name,
                step=step.name,
                duration_ms=duration,
            )

        return run
