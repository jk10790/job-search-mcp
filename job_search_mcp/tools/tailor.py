"""Tools that tailor the resume to a role and export the approved draft."""

from __future__ import annotations

import difflib
import hashlib
from typing import Any, Optional


from ..llm.session_executor import CompletionInvalid
from ..pipelines import resumable
from ..pipelines.context import PipelineServices, TailorRequest
from ..pipelines.context_serialization import tailor_context_from_dict, tailor_context_to_dict
from ..pipelines.definitions import build_fit_pipeline, build_tailor_pipeline, build_track_pipeline
from ..validation import requirements
from ..storage.resume_store import ResumeUnavailable
from ..storage import user_store
from ..storage.user_store import (
    LOCAL_USER_ID,
    mark_discovered_role_opened_in_tailor_for_user,
)
from ..tool_rendering import (
    TOKEN_CAP,
    estimate_tokens,
    paginate_text_blocks,
)
from .. import paths
from .. import report as report_module
from . import common
from .app import mcp


_PIPELINE_STEP_BUILDERS = {
    "evaluate_fit": build_fit_pipeline,
    "tailor_resume": build_tailor_pipeline,
}


def _pipeline_step_names(pipeline_name: str) -> list[str]:
    """All step names for a resumable pipeline, in order -- for computing "current step".

    `"tailor_preview"` (`tailor_dry_run`'s pipeline) is not a real pipeline
    builder -- it is `resumable.TAILOR_PREVIEW_STEPS`, the fixed subset
    `resumable._build_tailor_preview_pipeline` runs -- so it is handled
    directly rather than through `_PIPELINE_STEP_BUILDERS`, which holds the
    builders of the two real pipelines (an empty list for an unrecognised name).
    """
    if pipeline_name == "tailor_preview":
        return list(resumable.TAILOR_PREVIEW_STEPS)
    builder = _PIPELINE_STEP_BUILDERS.get(pipeline_name)
    if builder is None:
        return []
    return [step.name for step in builder().steps]


def _render_tailor_suspended(pipeline_name: str, suspended: resumable.Suspended) -> str:
    """A `resumable.Suspended` tailor(-preview) run, rendered like `_render_fit_suspended` but for `tailor_record`.

    Shared by `tailor_start`, `tailor_dry_run` and `tailor_record` -- all
    three can hand back a further question, and all three must say the same
    thing when they do: which task_id it is, the `run_id` every subsequent
    call must repeat back unchanged, and how to continue. `pipeline_name`
    (`"tailor_resume"` or `"tailor_preview"`) decides the wording of what
    happens once the run finishes: a preview renders its diff, a real run is
    read with `tailor_draft`.
    """
    rendered = common._capped_prepared_response(
        suspended.prepared_task, 1, "This should not happen for one role; report it. Retry with"
    )
    if rendered.startswith("Refusing to return this:"):
        return rendered

    is_preview = pipeline_name == "tailor_preview"
    tail = [f"\n\nrun_id: {suspended.run_id}"]
    tail.append(
        f"Answer the JSON shape above yourself, then call tailor_record(run_id={suspended.run_id!r}, "
        f"token=<prepare_token above>, completion=<your JSON answer>) to continue -- this may hand back "
        "ANOTHER question (a different task_id) before the run is done; keep answering and calling "
        "tailor_record with the same run_id until it reports finished."
    )
    if is_preview:
        tail.append(
            "This is a dry-run preview: it writes nothing, and once finished tailor_record renders the "
            "proposed diff as text directly."
        )
    else:
        tail.append(
            "Once it reports finished, call tailor_draft(run_id) to show the draft to the user; "
            "once approved, export it with tailor_export."
        )
    return rendered + "\n".join(tail)


def _render_tailor_preview_diff(role_id: Optional[int], context: Any) -> str:
    """The Finished result of a `tailor_dry_run` run: a unified diff of the proposed rewrite, capped and paginated.

    Built with `difflib.unified_diff` -- the exact mechanism
    `job_search_mcp/utils/diff.py::generate_diff_markdown` uses for the real,
    approved-draft diff -- but that function also writes the result to
    `change_logs/` on disk, which a dry run that "writes nothing" cannot do.
    So this reimplements only the diff-computation call, not the file write,
    rather than reusing that function directly.

    ASSUMPTION, per the plan's rule 6: `tailor_record`/`tailor_status` take no
    `offset` parameter (mirroring `fit_record`'s own signature exactly was
    the point of splitting them out), so an oversized diff has no pagination
    continuation to offer here the way `compare_roles`/`discover_list` do.
    Rather than silently truncate, this caps the diff at the token budget and
    says so plainly, pointing at `tailor_start` for the full draft -- honest
    about the limit even without a retry knob, which is strictly better than
    truncating without saying so.
    """
    original = context.original_resume_text or context.resume_text or ""
    tailored = context.tailored_resume or ""
    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(),
            tailored.splitlines(),
            fromfile="original resume",
            tofile="proposed tailored resume",
            lineterm="",
        )
    )

    label = f"role {role_id}" if role_id is not None else "this run"
    header = (
        f"Proposed changes for {label} -- a real tailoring pass, but nothing was written or published. "
        "Call tailor_start for a reviewable, persisted draft if this looks worth pursuing."
    )
    if not diff_lines:
        return header + "\n\nNo differences -- tailoring produced a draft identical to the original resume."

    body, next_offset, has_more = paginate_text_blocks(diff_lines, max_tokens=max(1, TOKEN_CAP - 300), sep="\n")
    rendered = f"{header}\n\n{body}"
    if has_more:
        rendered += (
            f"\n\n... diff truncated at the ~{TOKEN_CAP}-token cap ({len(diff_lines) - next_offset} more diff "
            "lines not shown) -- this preview has no further pages; call tailor_start for the full draft."
        )
    return rendered


def _role_id_from_run_row(row: dict) -> Optional[int]:
    """Best-effort `discovered_role_id` out of a stored run's request, for display only.

    `context.request.discovered_role_id` round-trips through
    `context_serialization.request_to_dict` (`dataclasses.asdict`) like any
    other plain field, so it is sitting right there in the stored row -- this
    just reaches for it defensively (a malformed or older row should never
    crash a status/record call over a label).
    """
    try:
        return ((row.get("context") or {}).get("request") or {}).get("discovered_role_id")
    except AttributeError:
        return None


@mcp.tool()
def tailor_start(role_id: int) -> str:
    """Begin tailoring a discovered role -- a MULTI-TURN exchange, same shape as fit_prepare/fit_record.

    Prefer `tailor_dry_run` first when you only want to know whether tailoring
    is worth it: that one also runs a real tailoring pass and is also
    multi-turn, but writes nothing (no strategy brief, no persisted draft) and
    shows the change as a diff instead of a draft you can export. Call THIS once
    you want an actual reviewable, persisted draft.

    Drives the tailor pipeline (`job_search_mcp.pipelines.resumable.start_tailor`)
    through the identical resumable spine `fit_prepare`/`fit_record` use, so
    with no API key configured on this backend, EVERY model call in that
    pipeline -- resume.parse, jd.analyze, fit.evaluate, the strategy brief,
    and the tailoring rewrite itself -- gets answered by you, not a provider.
    This first call returns the `run_id` and the FIRST question, rendered
    exactly like `fit_prepare` renders one.
    Read the "task:" line to see which task_id it actually is (usually
    `resume.parse` or `jd.analyze` first, not the tailoring task itself),
    answer it yourself, then call `tailor_record(run_id=<above>,
    token=<prepare_token above>, completion=<your JSON answer>)` to continue.
    Expect to be asked more than once before the run reports finished; use
    `tailor_status(run_id)` any time in between for a read-only progress
    check that does not consume a completion.

    When the run finishes, call `tailor_draft(run_id)`, show the draft to the
    user, and once approved, export it with `tailor_export`.

    Needs a saved resume (`resume_save`). The text is copied into the run when
    it starts, so re-saving mid-run does not change this run.

    This writes a run row, unlike `tailor_dry_run`. It writes nothing outside
    the local database.
    """
    user_id = LOCAL_USER_ID

    role = common._service().get_role_detail(user_id, role_id)
    if not role:
        return f"No role {role_id}."
    if role.get("inbox_state") == "dismissed":
        return "Restore this role before tailoring for it."

    jd_text = (role.get("raw_text") or "").strip()
    if not jd_text:
        return "This role has no stored job description text to tailor against. Open the posting instead."

    resume_text = common._saved_resume_text()
    if not resume_text:
        return f"Cannot start: {common._NO_RESUME}"
    request = TailorRequest(
        jd_text=jd_text,
        company=role.get("company") or "",
        job_title=role.get("job_title") or "",
        job_url=role.get("apply_url") or role.get("canonical_url"),
        resume_text=resume_text,
        local_user_id=user_id,
        discovered_role_id=role_id,
    )
    try:
        services = PipelineServices()
        result = resumable.start_tailor(request, services, user_id=user_id)
    except ResumeUnavailable as exc:
        return f"Cannot start: {exc}"

    try:
        mark_discovered_role_opened_in_tailor_for_user(user_id, role_id)
    except Exception:
        pass  # a run that already started is the product working; a bookkeeping miss must not undo that

    if isinstance(result, resumable.Suspended):
        return _render_tailor_suspended("tailor_resume", result)
    # The rare short-circuit (see fit_prepare's identical case): every model
    # call this run needed was already answered on an empty tape's own cache,
    # so it finished without ever asking a question. Nothing further to
    # persist here -- build_tailor_pipeline's only write (build_strategy) has
    # already happened inside resumable.start_tailor by the time we get here.
    return (
        f"tailor run {result.run_id} finished immediately (cached agent output) -- call "
        f"tailor_draft(run_id={result.run_id!r}) to read the draft."
    )


@mcp.tool()
def tailor_record(run_id: str, token: str, completion: str) -> str:
    """Persist your answer to ONE question of a `tailor_start`/`tailor_dry_run` multi-turn exchange.

    The `tailor_start`/`tailor_dry_run` equivalent of `fit_record` -- same
    shape, same contract: `run_id` must be the one the last response for this
    run returned, `token` must match the specific question you are answering
    right now (whatever task_id that response's "task:" line named), and a
    mismatch of either is rejected rather than guessed at. If the run is not
    finished yet, this returns ANOTHER question in the exact same shape
    `tailor_start`/`tailor_dry_run` use (same `run_id`) -- keep answering and
    calling this again until the response instead reports the run finished.

    What "finished" means depends on which tool started the run: a
    `tailor_start` run points you at `tailor_draft(run_id)` to read the draft
    (then `tailor_export` once the user approves); a `tailor_dry_run` run
    instead renders the proposed diff as text right here, since a preview
    has nothing to publish.

    An unknown run_id is reported as not found.
    """

    row = resumable.get_run(run_id)
    if not row:
        return f"No tailor run {run_id!r}."

    pipeline_name = row.get("pipeline") or ""
    if common._run_lacks_resume(row):
        return common._restart_message("tailor_dry_run" if pipeline_name == "tailor_preview" else "tailor_start")
    try:
        services = PipelineServices()
        result = resumable.resume(run_id, token, completion, services)
    except (resumable.RunNotFound, resumable.WrongRun, ValueError) as exc:
        return f"Not recorded: {exc}"
    except CompletionInvalid as exc:
        return f"Not recorded: {exc}"
    except ResumeUnavailable as exc:
        return f"Not recorded: {exc}"

    if isinstance(result, resumable.Suspended):
        return _render_tailor_suspended(pipeline_name, result)

    if pipeline_name == "tailor_preview":
        return _render_tailor_preview_diff(_role_id_from_run_row(row), result.context)

    return (
        f"tailor run {run_id} finished -- call tailor_draft(run_id={run_id!r}) to read the draft, show it to "
        "the user, and once approved, export it with tailor_export."
    )


@mcp.tool()
def tailor_status(run_id: str) -> str:
    """Read-only progress check on a `tailor_start`/`tailor_dry_run` run. Never advances it and never costs a completion.

    Reports the pipeline (`tailor_resume` for a real draft, `tailor_preview`
    for a `tailor_dry_run` preview), status, which step is currently in
    flight (the first one not yet completed -- the first one not yet completed), and whether a completion is awaited. It never returns the
    stored resume/JD text or a prompt, and it never calls `resumable.resume`
    -- to actually answer a pending question, use `tailor_record` instead.

    An unknown run_id is reported as not found.
    """
    row = resumable.get_run(run_id)
    if not row:
        return f"No tailor run {run_id!r}."

    completed_steps = list(row.get("completed_steps") or [])
    pipeline_name = row.get("pipeline") or ""
    step_names = _pipeline_step_names(pipeline_name)
    current_step = next((name for name in step_names if name not in completed_steps), None)
    pending_task = row.get("pending_task") or {}
    lines = [
        f"run_id: {run_id}",
        f"pipeline: {pipeline_name}",
        f"status: {row.get('status')}",
        f"awaiting_completion: {row.get('status') == 'awaiting_completion'}",
        f"current_step: {current_step or '(none -- finished or failed)'}",
    ]
    if pending_task.get("task_id"):
        lines.append(f"pending_task_id: {pending_task.get('task_id')}")
    if row.get("error"):
        lines.append(f"error: {row.get('error')}")
    if pipeline_name != "tailor_preview" and row.get("status") == "completed":
        lines.append(f"next: tailor_draft(run_id={run_id!r})")
    return "\n".join(lines)


@mcp.tool()
def tailor_dry_run(role_id: int) -> str:
    """Preview what tailoring would change, as a diff -- a real rewrite, but writes nothing. Check before tailor_start.

    MULTI-TURN, same shape as `tailor_start`/`fit_prepare`/`fit_record` -- NOT
    free. Drives the same resumable spine, restricted to
    `resumable.TAILOR_PREVIEW_STEPS` (load the resume, parse it, analyze the
    JD, judge fit, then actually rewrite the resume) -- so with no API key
    configured on this backend, you will be asked for `resume.parse`,
    `jd.analyze`, `fit.evaluate`, and the tailoring rewrite itself, same as
    `tailor_start`. Answer each with `tailor_record(run_id=<above>,
    token=<prepare_token above>, completion=<your JSON answer>)`; once
    finished, `tailor_record` renders the proposed change as a unified diff
    against the original resume, capped and paginated, right there in its
    response -- a preview run has nothing to export.

    ASSUMPTION, written down per the plan's rule 6:
    `resumable.TAILOR_PREVIEW_STEPS` deliberately excludes `build_strategy`
    -- a REQUIRED, non-optional step of the full tailor pipeline that
    unconditionally persists a strategy brief the moment a run reaches it,
    and not one of `tailor_resume`'s own declared dependencies -- and also
    excludes `humanize`/`score_ats`/`validate`/`enforce_grounding`/
    `build_review`, since nothing about "is this worth tailoring" needs a
    scored, humanized, re-validated draft. See `resumable.py`'s comment on
    `TAILOR_PREVIEW_STEPS` for the full reasoning. What is left still makes a
    real `ResumeTailorAgent.tailor()` call -- this is not free, and it is not
    a summary of a previously recorded verdict; it is a genuine tailoring
    pass whose result is shown and then discarded.

    Call `tailor_start` for an actual persisted draft once this preview says
    it's worth it; that one is read with `tailor_draft` and, once the user
    approves, exported with `tailor_export`.

    Needs a saved resume (`resume_save`).
    """
    user_id = LOCAL_USER_ID

    role = common._service().get_role_detail(user_id, role_id)
    if not role:
        return f"No role {role_id}."
    if role.get("inbox_state") == "dismissed":
        return "Restore this role before previewing a tailor for it."

    jd_text = (role.get("raw_text") or "").strip()
    if not jd_text:
        return "This role has no stored job description text to tailor against. Open the posting instead."

    resume_text = common._saved_resume_text()
    if not resume_text:
        return f"Cannot start: {common._NO_RESUME}"
    request = TailorRequest(
        jd_text=jd_text,
        company=role.get("company") or "",
        job_title=role.get("job_title") or "",
        job_url=role.get("apply_url") or role.get("canonical_url"),
        resume_text=resume_text,
        local_user_id=user_id,
        discovered_role_id=role_id,
    )
    try:
        services = PipelineServices()
        result = resumable.start_tailor_preview(request, services, user_id=user_id)
    except ResumeUnavailable as exc:
        return f"Cannot start: {exc}"

    if isinstance(result, resumable.Suspended):
        return _render_tailor_suspended("tailor_preview", result)
    # Rare short-circuit, as with fit_prepare/tailor_start: every call this
    # run needed was already on an empty tape's own cache. Nothing was
    # written along the way -- TAILOR_PREVIEW_STEPS has no persisting step --
    # so rendering the diff directly here is exactly as safe as doing it from
    # tailor_record.
    return _render_tailor_preview_diff(role_id, result.context)


def _draft_id(tailored_text: str) -> str:
    """Short fingerprint of the exact draft text. `tailor_export` demands it back, which proves the caller read THIS draft."""
    return hashlib.sha256((tailored_text or "").encode("utf-8")).hexdigest()[:12]


def _completed_tailor_run(run_id: str, tool: str):
    """`(refusal, row, context)` for a finished, owned `tailor_start` run; the context is rehydrated through `tailor_context_from_dict`.

    Unknown and unowned runs give the same "No tailor run" reply as the other
    tailor tools. The services are prepare-only: nothing here
    can call a model.
    """
    row = resumable.get_run(run_id)
    if not row:
        return f"No tailor run {run_id!r}.", None, None
    pipeline_name = row.get("pipeline") or ""
    if pipeline_name == "tailor_preview":
        return (
            (
                f"Run {run_id} is a tailor_dry_run preview: it produced a diff, not a draft, and there is "
                f"nothing to {tool}. Call tailor_start for a real draft."
            ),
            None,
            None,
        )
    if pipeline_name != "tailor_resume":
        return f"Run {run_id} is a {pipeline_name or 'unknown'} run, not a tailor run.", None, None
    if row.get("status") != "completed":
        return (
            (
                f"Run {run_id} is not finished (status: {row.get('status')}). Finish it with tailor_record "
                f"first; check tailor_status({run_id!r})."
            ),
            None,
            None,
        )
    services = PipelineServices()
    context = tailor_context_from_dict(row.get("context") or {}, services=services)
    if not (context.tailored_resume or "").strip():
        return f"Run {run_id} finished but holds no tailored resume text.", None, None
    return None, row, context


def _render_validation(context: Any) -> list[str]:
    validation = context.validation
    if validation is None:
        return ["validation: none recorded"]
    issues = list(validation.issues or [])
    lines = [
        f"validation: quality {validation.quality_score}/100, {'valid' if validation.is_valid else 'NOT valid (has errors)'}"
    ]
    for severity, label in (("error", "ERROR"), ("warning", "warning")):
        for issue in [i for i in issues if i.severity == severity][:20]:
            hint = f" -- suggestion: {issue.suggestion}" if issue.suggestion else ""
            lines.append(f"  {label} [{issue.category}] {issue.message}{hint}")
    infos = [i for i in issues if i.severity == "info"]
    if infos:
        lines.append(f"  ({len(infos)} info note(s) not listed)")
    flagged = list((validation.metric_provenance or {}).get("flagged") or [])
    if flagged:
        lines.append(
            "  UNVERIFIED NUMBERS still in the draft after the grounding pass (not traceable to the source "
            f"resume): {', '.join(str(f) for f in flagged)}. Tell the user."
        )
    else:
        lines.append("  grounding: no unverified numbers remain. (What the grounding pass removed is not recorded.)")
    return lines


def _requirement_parts(context: Any) -> tuple[Optional[dict], Optional[list], Optional[dict]]:
    """`(report, recruiter search, additions)` computed by code from the stored run; all None without a report.

    The must-have verdicts stay based on the ORIGINAL resume (they were recorded
    at fit time); only the search and the additions are recomputed on the draft.
    """
    report = getattr(context.evaluation, "requirement_report", None)
    if not report:
        return None, None, None
    jd = context.analyzed_jd
    draft = context.tailored_resume or ""
    title = (context.request.job_title or getattr(jd, "job_title", "") or "").strip()
    search = requirements.recruiter_search(draft, getattr(jd, "must_haves", None) or [], title)
    flagged = list((getattr(context.validation, "metric_provenance", None) or {}).get("flagged") or [])
    new = requirements.new_in_draft(
        context.original_resume_text or context.resume_text or "",
        draft,
        flagged,
    )
    return report, search, new


def _requirement_block(context: Any) -> str:
    """Requirement check, recruiter search and the draft's additions, all computed by code from the stored run."""
    return requirements.render_block(*_requirement_parts(context))


def _draft_report(context: Any, run_id: str, draft_id: str) -> str:
    """The HTML report of a finished draft, from the same data `tailor_draft` prints."""
    report, search, new = _requirement_parts(context)
    validation = context.validation
    request = context.request
    return report_module.draft_report(
        {
            "job_title": request.job_title,
            "company": request.company,
            "run_id": run_id,
            "draft_id": draft_id,
            "requirement_report": report,
            "search": search,
            "new": new,
            "validation": None
            if validation is None
            else {
                "quality_score": validation.quality_score,
                "is_valid": validation.is_valid,
                "issues": [
                    {"severity": i.severity, "category": i.category, "message": i.message, "suggestion": i.suggestion}
                    for i in validation.issues or []
                ],
                "flagged": list((validation.metric_provenance or {}).get("flagged") or []),
            },
            "original": context.original_resume_text or context.resume_text or "",
            "draft": context.tailored_resume,
        }
    )


@mcp.tool()
def tailor_draft(run_id: str, offset: int = 0) -> str:
    """Read the finished tailored resume of a `tailor_start` run, in chat. Read-only: writes nothing, calls no model.

    Shows role/company, a code-written requirement check (must-haves, recruiter
    search, what the draft adds that is not in the resume; show it unchanged),
    the validation issues and warnings (plus any unverified numbers the
    grounding pass left in), then the FULL tailored resume text, paginated under the response cap by lines.
    If a "more" note appears, call again with the offset it names until you
    have shown the whole draft -- every page is reachable. Also returns the
    `draft_id` that `tailor_export` requires.

    SHOW THE DRAFT (and any issues) TO THE USER. Once they approve this draft,
    export it with `tailor_export`.
    """
    refusal, row, context = _completed_tailor_run(run_id, "read")
    if refusal:
        return refusal

    text = context.tailored_resume
    lines = text.split("\n")
    start = max(0, int(offset))
    if start >= len(lines):
        return f"offset {start} is past the end of the draft ({len(lines)} lines)."
    draft_id = _draft_id(text)
    request = context.request
    head = [
        f"Tailored draft for {request.job_title or 'the role'} at {request.company or 'the company'} "
        f"(run_id: {run_id}, draft_id: {draft_id})"
    ]
    if start == 0:
        head.append(_requirement_block(context))
        head.extend(_render_validation(context))
    head_text = "\n".join(head)

    body, next_offset, has_more = paginate_text_blocks(
        lines,
        offset=start,
        max_tokens=max(1, TOKEN_CAP - _DRAFT_OVERHEAD_TOKENS - estimate_tokens(head_text)),
        sep="\n",
    )
    out = f"{head_text}\n\n--- draft (lines {start + 1}-{next_offset} of {len(lines)}) ---\n{body}\n--- end of page ---"
    if has_more:
        out += (
            f"\n\n{len(lines) - next_offset} more line(s). Call tailor_draft({run_id!r}, offset={next_offset}) "
            "to continue, and show the user the whole draft."
        )
    else:
        out += (
            "\n\nShow this draft to the user. Once they approve it, ask whether they want docx, pdf or both, "
            f"then export it with tailor_export(run_id={run_id!r}, draft_id={draft_id!r}, formats='docx,pdf')."
        )
    return common.with_report(out, f"draft-{draft_id}.html", lambda: _draft_report(context, run_id, draft_id))


_DRAFT_OVERHEAD_TOKENS = 600  # the paging note and instructions appended after the page


_EXPORT_FORMATS = ("docx", "pdf")


@mcp.tool()
def tailor_export(run_id: str, draft_id: str, formats: str = "docx,pdf", mark_applied: bool = False) -> str:
    """Write an approved tailored draft to local .docx and/or .pdf files. Only after the user explicitly approved THIS draft in chat.

    Call only after `tailor_draft(run_id)` was shown to the user and they
    approved it. ASK which format(s) they want -- docx, pdf or both -- and pass
    them comma-separated in `formats`. `draft_id` is the fingerprint
    `tailor_draft` printed; a mismatch is refused, which is how this proves the
    draft was read. No model is called and nothing is sent anywhere: files go
    to the exports folder of the data dir (or `JOB_SEARCH_EXPORT_DIR`),
    never overwriting an earlier export.

    `mark_applied` (default False) additionally records the role as "applied"
    in the application tracker -- exporting is NOT applying, so pass True only
    if the user says they applied. A role already recorded is just reported.

    The reply lists the absolute file paths. Give them to the user. Never
    upload them anywhere unasked.
    """
    refusal, row, context = _completed_tailor_run(run_id, "export")
    if refusal:
        return refusal

    if (draft_id or "").strip().lower() != _draft_id(context.tailored_resume):
        return (
            f"Refusing to export: draft_id {draft_id!r} does not match this run's draft. Call "
            f"tailor_draft({run_id!r}), show the user the draft, and use the draft_id it prints."
        )
    wanted = [f.strip().lower() for f in str(formats or "").split(",") if f.strip()]
    if not wanted or any(f not in _EXPORT_FORMATS for f in wanted) or len(set(wanted)) != len(wanted):
        return f"formats must be docx, pdf or docx,pdf (got {formats!r}). Ask the user which they want."

    request = context.request
    base_name = (
        " - ".join(p for p in ((request.company or "").strip(), (request.job_title or "").strip()) if p)
        or "Tailored resume"
    )
    try:
        from ..storage.resume_export import ResumeExportError, export_resume

        files = export_resume(context.tailored_resume, paths.export_dir(), base_name, formats=tuple(wanted))
    except ResumeExportError as exc:
        return f"Not exported: {exc}"
    except OSError as exc:
        return f"Not exported: could not write the files ({type(exc).__name__})."

    lines = ["Exported:"] + [f"  {p.resolve()}" for p in files]
    if mark_applied:
        lines.append(_record_applied(run_id, context))
    else:
        lines.append("Not marked as applied (exporting is not applying).")
    lines.append("Give these files to the user.")
    return "\n".join(lines)


def _record_applied(run_id: str, context: Any) -> str:
    """Record the run's role as applied in the application tracker; one line saying what happened. Never raises.

    The `track_application` step, run alone: no model. Idempotent -- a run that already has an application
    reports it instead of recording another. For `tailor_export(mark_applied=True)`.
    """
    if context.application_id:
        return f"Application #{context.application_id} is already recorded."
    context.request.track_application = True
    try:
        records = {r.name: r for r in build_track_pipeline().run(context, only=["track_application"]).steps}
    except Exception as exc:  # bookkeeping: the caller's own work is already done
        return f"NOT recorded as applied: {exc}"
    if not context.application_id:
        track = records.get("track_application")
        return f"NOT recorded as applied: {(track.error if track else None) or 'the tracker step did not run'}."
    try:
        user_store.update_pipeline_run(run_id, context=tailor_context_to_dict(context))
    except Exception as exc:
        return (
            f"Recorded as applied (application #{context.application_id}), but could not be saved to the run ({exc})."
        )
    return f"Recorded as applied (application #{context.application_id})."
