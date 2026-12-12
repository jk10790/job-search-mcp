"""Tools that triage and compare roles and evaluate fit in the caller's own session."""

from __future__ import annotations

from typing import Any


from .. import report
from ..config import settings
from ..llm.session_executor import CompletionInvalid, prepare_task
from ..pipelines import resumable
from ..validation import requirements
from ..services.discovery.freshness import compute_freshness_for_roles
from ..storage.resume_store import ResumeUnavailable
from ..storage.user_store import (
    LOCAL_USER_ID,
)
from ..tool_rendering import (
    COMPARE_TABLE_HEADER,
    TOKEN_CAP,
    compare_row_block,
    paginate_text_blocks,
)
from . import common
from .app import mcp


# Sanity ceiling on how many role_ids a single compare_roles/triage_prepare
# call will even attempt to look up, independent of the token cap below --
# this is about not hammering the database with a pathological request, not
# about the response size (which is enforced separately, and per-call, since
# it depends on how much text each role actually carries).
_MAX_ROLE_IDS_PER_CALL = 2000


# ---------------------------------------------------------------------------
# plan_search
# ---------------------------------------------------------------------------


def _plan_search_mechanical_facts(user_id: int) -> dict[str, Any]:
    """The zero-token facts `plan_search` can compute for free -- catalog size, brief filters,
    caps, and what is NOT polled. Fed into `search.plan`'s human template as-is; the RULES that
    turn these facts into an actual plan (which companies to skip and why, whether to ask a
    clarifying question, never exceeding 40 roles) live in the task's system prompt, not here --
    see `plan_search`'s own docstring for why this split moved from Python into the prompt.

    `enabled=False` short-circuits `plan_search` before it ever renders the task -- there is no
    plan worth reasoning about when discovery itself is not configured on this instance.
    """
    service = common._service()
    status = service.get_status()
    if not status.get("enabled"):
        return {
            "enabled": False,
            "reason": f"discovery is not available on this instance: {status.get('reason')}",
        }

    provider = service.provider
    if provider is not None and getattr(provider, "catalog", None) is not None:
        companies = provider.catalog.supported_companies()
        catalog_summary = (
            f"Tier A: {len(companies)} tracked companies (public ATS feeds, polled directly). "
            "Tier B (Indeed, Dice) and Tier C (open web) are NOT searched by this server -- search "
            "those yourself with your own tools, then hand results to ingest_jobs(source, jobs) / "
            "ingest_posting(url) / company_add(name_or_url)."
        )
    else:
        catalog_summary = "Tier A catalog unavailable."

    brief = common._brief_service().get_active_brief(user_id)
    if brief:
        derived = brief.get("derived_criteria") or {}
        catalog_summary += (
            f" Active brief v{brief['version']}: role_families={derived.get('role_families') or 'any'}, "
            f"seniority={derived.get('seniority') or 'any'}, "
            f"{len(derived.get('hard_filters') or [])} hard filter(s), "
            f"{len(derived.get('research_questions') or [])} research question(s) "
            "(these need web_research on shortlisted roles, not a search filter)."
        )
    else:
        catalog_summary += " No accepted brief yet -- call brief_get() first if that matters to the plan."

    catalog_summary += f" Review set is capped at {settings.discover_max_display_results} roles."
    return {
        "enabled": True,
        "catalog_summary": catalog_summary,
        "brief_body": brief.get("body_yaml") if brief else "",
    }


@mcp.tool()
def plan_search(intent: str) -> str:
    """Render a REAL search plan for YOU to reason out and answer -- call this before discover_search, every time.

    This is the workflow's central beat: the user gets a chance to correct scope in one sentence
    ("drop anything not remote-first") before anything is fetched.

    This used to compute a plan mechanically in Python and then tell you, in
    a comment, to separately go read `job_search_mcp/prompts/library/
    search.plan.md`'s RULES yourself and improve on the mechanical result --
    a registered task nothing ever rendered. That split let the RULES
    (estimate cost honestly, make skips as visible as includes, never
    propose more than 40 roles, ask at most one clarifying question) go
    unapplied in practice: a mechanical plan cannot itself decide which
    companies to skip and why, or whether the brief is ambiguous enough to
    ask about. So this now renders the `search.plan` task directly, the same
    two-phase way `fit_prepare`/`triage_prepare` do -- its SYSTEM prompt IS
    those RULES, and its human template is filled with exactly the facts
    this server can compute for free (catalog size, active brief filters,
    caps) rather than anything invented. Answer the JSON shape it demands
    yourself, present the plan it asks you to produce (sources, skips,
    estimate, `expected_roles_for_review`, its one optional `question`) to
    the user, and wait for their approval or a one-sentence correction.

    Like `fit_prepare`/`triage_prepare`, this makes no model call and fetches
    no feeds itself -- the cost is only in the answer YOU then reason out.
    Still no `plan_search_record`: nothing here is persisted (the plan's own
    rule 6 assumption from before still holds), so once approved, call
    `discover_search(...)` yourself with the criteria you settled on.

    NOTE on a prior version of this tool: it also called `ctx.elicit` to ask
    the connected client for approval directly, when supported. That only
    worked because the old plan was fully computed synchronously inside this
    one call -- there was a finished plan to elicit approval on. Now the
    actual plan only exists after YOU answer this prompt, which happens
    between MCP calls, so there is nothing yet to elicit approval on at the
    point this tool returns; ask for approval in the ordinary conversation
    turn instead, exactly like every other `*_prepare` tool in this file
    (none of which use `ctx.elicit` either).
    """
    if not (intent or "").strip():
        return "plan_search needs an intent: say in a sentence what to search for, e.g. 'senior frontend roles at fintech companies'."
    user_id = LOCAL_USER_ID

    facts = _plan_search_mechanical_facts(user_id)
    if not facts.get("enabled"):
        return facts.get("reason", "discovery is not available on this instance.")

    last_sweep = common._last_sweep_at(user_id)
    prepared = prepare_task(
        "search.plan",
        brief_yaml=facts.get("brief_body") or "(no accepted brief yet -- reason from stated intent alone)",
        catalog_summary=facts["catalog_summary"],
        last_sweep_summary=f"last inbox change: {last_sweep}" if last_sweep else "no sighting history recorded yet",
        intent=intent.strip(),
    )
    rendered = common._capped_prepared_response(
        prepared, 1, "This should not happen for one plan; report it. Retry with"
    )
    if rendered.startswith("Refusing to return this:"):
        return rendered
    return rendered + (
        "\n\nAnswer the JSON shape above yourself, following its RULES exactly (never propose a plan "
        "expecting more than 40 roles; ask at most one clarifying question, and only if the brief is "
        "genuinely ambiguous). Present the resulting plan to the user and wait for approval or a "
        "correction -- there is no plan_search_record, nothing here is persisted -- then call "
        "discover_search(...) yourself with the criteria you settled on."
    )


# ---------------------------------------------------------------------------
# Session-first triage and fit
# ---------------------------------------------------------------------------


@mcp.tool()
def triage_prepare(role_ids: list[int], core_domain: str = "", centrality_test: str = "") -> str:
    """Render a batch triage question for YOU to answer: is each role's core work central, or a footnote?

    Prefer this over reading each role with `discover_role` one at a time --
    that costs a full job description per role; this costs one compact
    question per posting, batched. Call `triage_record` with your own answer
    afterwards to persist it (visible on the role from then on, e.g. in
    `discover_list` and `compare_roles`).

    `core_domain`/`centrality_test` default to the active brief's compiled
    values (`brief_get`) when not given -- pass them explicitly only when
    testing a hypothesis that differs from the accepted brief. Refuses (with
    no partial answer) rather than truncating when a batch would render over
    the token cap -- read the message for a batch size that will actually
    fit and split role_ids yourself.
    """
    user_id = LOCAL_USER_ID

    if len(role_ids) > _MAX_ROLE_IDS_PER_CALL:
        return f"Too many role_ids ({len(role_ids)}); split into batches of at most {_MAX_ROLE_IDS_PER_CALL}."

    if not core_domain or not centrality_test:
        brief = common._brief_service().get_active_brief(user_id)
        derived = (brief or {}).get("derived_criteria") or {}
        core_domain = core_domain or derived.get("core_domain") or ""
        centrality_test = centrality_test or derived.get("centrality_test") or ""
    if not core_domain or not centrality_test:
        return (
            "triage_prepare needs core_domain and centrality_test. Neither was given, and the active "
            "brief (brief_get()) has none compiled yet. Pass them explicitly, or compile the brief first."
        )

    try:
        prepared = common._service().prepare_triage(user_id, role_ids, core_domain, centrality_test)
    except ValueError as exc:
        return f"Cannot prepare: {exc}"

    rendered = common._capped_prepared_response(prepared, len(role_ids), "Retry with")
    if rendered.startswith("Refusing to return this:"):
        return rendered
    return rendered + (
        f"\n\nAnswer the JSON shape above yourself, then call triage_record(role_ids={role_ids!r}, "
        f"token=<prepare_token above>, completion=<your JSON answer>) to persist it."
    )


@mcp.tool()
def triage_record(role_ids: list[int], token: str, completion: str) -> str:
    """Persist your own answer to a `triage_prepare` batch. Rejects a mismatched or unquoted verdict.

    `role_ids` must be the exact same list `triage_prepare` was called with
    (no fewer, no more, no substitutions) -- this is what stops a completion
    meant for one batch being recorded against a different one. Every
    verdict other than "unclear" must carry the supporting quote
    `discover.triage.md` requires; a verdict with no quote is refused
    outright rather than stored as an assertion with nothing behind it.
    """
    user_id = LOCAL_USER_ID

    brief = common._brief_service().get_active_brief(user_id)
    brief_version = brief.get("version") if brief else None

    try:
        result = common._service().record_triage(user_id, role_ids, token, completion, brief_version=brief_version)
    except CompletionInvalid as exc:
        return f"Not recorded: {exc}"

    roles = result.get("roles") or []
    lines = [f"triage recorded for {len(roles)} role(s):"]
    for role in roles:
        if not role:
            continue
        lines.append(f"  [{role.get('id')}] {role.get('triage_verdict')}: {role.get('triage_reason')}")
    return "\n".join(lines)


def _render_fit_suspended(role_id: int, suspended: resumable.Suspended) -> str:
    """A `resumable.Suspended` fit run, rendered like any other `*_prepare` response.

    Shared by `fit_prepare` and `fit_record` -- both can hand back a further
    question, and both must say the same thing when they do: which task_id
    this is (the "task:" line `_render_prepared` renders is NOT always
    `fit.evaluate` -- see `fit_prepare`'s own docstring), and the `run_id`
    every subsequent `fit_record` call for this exchange must repeat back
    unchanged.
    """
    rendered = common._capped_prepared_response(
        suspended.prepared_task, 1, "This should not happen for one role; report it. Retry with"
    )
    if rendered.startswith("Refusing to return this:"):
        return rendered
    return rendered + (
        f"\n\nrun_id: {suspended.run_id}\n"
        f"Answer the JSON shape above yourself, then call fit_record(role_id={role_id}, "
        f"run_id={suspended.run_id!r}, token=<prepare_token above>, completion=<your JSON answer>) to "
        "continue -- this may hand back ANOTHER question (a different task_id) before a verdict is "
        "persisted; keep answering and calling fit_record with the same run_id until it reports a score."
    )


def _render_fit_recorded(role_id: int, result: dict) -> str:
    evaluation = result["evaluation"]
    text = (
        f"fit recorded for [{role_id}]: {evaluation.get('score')}/10, should_apply={evaluation.get('should_apply')}\n"
        f"matching: {', '.join(evaluation.get('matching_areas') or []) or 'none'}\n"
        f"missing: {', '.join(evaluation.get('missing_areas') or []) or 'none'}"
    )
    role = result.get("role") or {}
    line = common._sponsorship_line(role.get("company"))
    text = f"{text}\n{line}" if line else text
    return common.with_report(
        f"{text}\n\n{requirements.render_block(evaluation.get('requirement_report'))}",
        f"fit-{role_id}.html",
        lambda: report.fit_report(role, evaluation, line),
    )


@mcp.tool()
def fit_prepare(role_id: int) -> str:
    """Render the FIRST fit-evaluation question for YOU to answer -- part of a MULTI-TURN exchange.

    Needs a saved resume (`resume_save`); the run keeps the exact text it started
    with, so re-saving the resume mid-exchange does not change it.

    Prefer this over any server-side "evaluate fit" call -- there isn't one
    exposed here on purpose: fit judgement is meant to run under the user's
    own subscription and model choice, not spend an API key on this
    backend's behalf.

    UNLIKE `triage_prepare`/`triage_record` (one prompt, one answer), this is
    NOT guaranteed to complete in a single `fit_prepare` + one `fit_record`
    round trip. Reaching `fit.evaluate` first requires parsing the resume
    and analysing the job description (`resume.parse`, `jd.analyze`), and
    with no API key configured on this backend those need answering by you
    too -- routed through the resumable pipeline spine
    (`job_search_mcp.pipelines.resumable.start_fit`) rather than run headless.
    So this call may hand back ANY of those three questions first, not
    always `fit.evaluate` -- read the "task:" line in the response to see
    which one. A `run_id` in the response ties the whole exchange together:
    pass it, unchanged, to every `fit_record` call for this role, and expect
    to be asked more than once before a verdict lands.
    """
    user_id = LOCAL_USER_ID
    resume_text = common._saved_resume_text()
    if not resume_text:
        return f"Cannot prepare: {common._NO_RESUME}"
    try:
        result = common._service().start_role_fit(user_id, role_id, resume_text=resume_text)
    except KeyError:
        return f"No role {role_id}."
    except ResumeUnavailable as exc:
        return f"Cannot prepare: {exc}"

    if isinstance(result, resumable.Suspended):
        return _render_fit_suspended(role_id, result)
    # The rare short-circuit path (see start_role_fit's docstring): every
    # answer this run needed was already cached, so it finished -- and was
    # already persisted -- without ever asking you anything.
    return _render_fit_recorded(role_id, result)


@mcp.tool()
def fit_record(role_id: int, run_id: str, token: str, completion: str) -> str:
    """Persist your answer to ONE question of a multi-turn `fit_prepare`/`fit_record` exchange.

    `run_id` must be the one `fit_prepare` (or the previous `fit_record` call
    in this same exchange) returned for this role -- it is rejected if it
    belongs to a different role or a different user. `token` must match the
    specific question you are answering right now (whatever task_id the last
    response's "task:" line named -- `resume.parse`, `jd.analyze`, or
    `fit.evaluate`), not necessarily `fit.evaluate` itself.

    If the run is not finished yet, this returns ANOTHER question in the
    exact same shape `fit_prepare` uses (same `run_id`) -- keep answering and
    calling this again until the response instead reports a persisted score.
    Once finished, writes fit_score/should_apply to the role.
    """
    user_id = LOCAL_USER_ID
    row = resumable.get_run(run_id)
    if row and common._run_lacks_resume(row):
        return common._restart_message("fit_prepare")
    try:
        result = common._service().continue_role_fit(user_id, role_id, run_id, token, completion)
    except KeyError:
        return f"No role {role_id}."
    except (resumable.RunNotFound, resumable.WrongRun, ValueError, PermissionError) as exc:
        return f"Not recorded: {exc}"
    except CompletionInvalid as exc:
        return f"Not recorded: {exc}"
    except ResumeUnavailable as exc:
        return f"Not recorded: {exc}"

    if isinstance(result, resumable.Suspended):
        return _render_fit_suspended(role_id, result)
    return _render_fit_recorded(role_id, result)


# ---------------------------------------------------------------------------
# compare_roles -- pure formatting, no model call, ever
# ---------------------------------------------------------------------------


@mcp.tool()
def compare_roles(role_ids: list[int], offset: int = 0) -> str:
    """One table of already-recorded fit/triage/freshness for several roles. Never calls a model.

    Prefer this over reading each role individually with `discover_role`
    once you have already run `fit_prepare`/`fit_record` and/or
    `triage_prepare`/`triage_record` on the set -- this is pure formatting
    over what those already wrote, at zero additional cost. A role with no
    fit or triage recorded yet says exactly that ("not evaluated" / "not
    triaged") rather than inventing a verdict -- if you see either of those,
    the answer is to go run the corresponding `*_prepare` tool, not to guess.
    """
    user_id = LOCAL_USER_ID

    if not role_ids:
        return "compare_roles: no role_ids given."
    if len(role_ids) > _MAX_ROLE_IDS_PER_CALL:
        return f"Too many role_ids ({len(role_ids)}); split into batches of at most {_MAX_ROLE_IDS_PER_CALL}."

    service = common._service()
    found = {role_id: service.get_role_detail(user_id, role_id) for role_id in dict.fromkeys(role_ids)}
    try:
        evidence_by_role = compute_freshness_for_roles([role for role in found.values() if role])
    except Exception:
        evidence_by_role = {}
    blocks: list[str] = []
    for role_id in role_ids:
        role = found[role_id]
        if not role:
            blocks.append(f"[role_id {role_id}] (not found)")
            continue

        fit = None
        if role.get("fit_score") is not None:
            fit = {"score": role.get("fit_score"), "should_apply": role.get("fit_should_apply")}

        triage = None
        if role.get("triage_verdict"):
            triage = {"verdict": role.get("triage_verdict"), "reason": role.get("triage_reason")}

        freshness_summary = (evidence_by_role.get(int(role_id)) or {}).get("summary")

        blocks.append(
            compare_row_block(
                {
                    "role_id": role_id,
                    "company": role.get("company"),
                    "job_title": role.get("job_title"),
                    "fit": fit,
                    "triage": triage,
                    "freshness_summary": freshness_summary,
                }
            )
        )

    body, next_offset, has_more = paginate_text_blocks(
        blocks, offset=max(0, int(offset)), max_tokens=max(1, TOKEN_CAP - 300)
    )
    rendered = f"{COMPARE_TABLE_HEADER}\n\n{body}"
    if has_more:
        rendered += (
            f"\n\n... {len(blocks) - next_offset} more not shown (would exceed the ~{TOKEN_CAP}-token cap) "
            f"-- call compare_roles again with offset={next_offset}."
        )
    return rendered
