"""Tools that author, compile, accept and amend the search brief."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


from ..llm.session_executor import CompletionInvalid, extract_json_response
from ..services.brief_service import BriefError
from ..storage.user_store import (
    LOCAL_USER_ID,
    list_discovered_role_feedback_for_user,
    list_discovered_roles_for_user,
)
from ..tool_rendering import (
    TOKEN_CAP,
    estimate_tokens,
)
from . import common
from .app import mcp


# ---------------------------------------------------------------------------
# search brief
# ---------------------------------------------------------------------------


# The brief is free-form YAML: only the top-level keys must be plain words (no
# sentences). This placeholder shows the shape only: every <...> is filled from
# what the user said, and a section the user did not speak to is left out.
_EXAMPLE_BRIEF = """\
level:
  floor: <only if the user named a level>
  rationale: "<the user's own reason>"
domain:
  core: [<technologies or fields the user named>]
  rationale: "<the user's own reason>"
location:
  remote: <preferred | required | no, as the user said>
  onsite_ok: [<places the user named>]
  rationale: "<the user's own reason>"
immigration:
  needs_sponsorship: <true | false, as the user said>
  rationale: "<the user's own reason>"
"""


@mcp.tool()
def brief_get() -> str:
    """Read the user's active search brief -- call this before searching or triaging.

    The brief is the only place criteria live: it is what
    `triage_prepare` reads `core_domain`/`centrality_test` from by default,
    and what a thoughtful `plan_search` should be built around. If there is
    no accepted brief yet, this tells you how to create one rather than
    just saying "none" -- read that message rather than guessing the format.
    """
    user_id = LOCAL_USER_ID

    service = common._brief_service()
    brief = service.get_active_brief(user_id)
    if brief:
        return f"active brief v{brief['version']} (accepted {brief.get('accepted_at')}):\n\n{brief['body_yaml']}"

    versions = service.list_brief_versions(user_id)
    if versions:
        latest = versions[0]
        return (
            f"No accepted brief yet. Draft v{latest['version']} exists but is not active -- "
            f"read it, confirm with the user, then call brief_compile_prepare(version={latest['version']}) "
            f"(skip if it was already compiled) and finally brief_accept(version={latest['version']}):\n\n"
            f"{latest['body_yaml']}"
        )
    return (
        "No search brief yet. Write one in prose/YAML covering the user's level, domain, product context, "
        "locations, and any visa or interview needs, with a `rationale` for each. To drop postings that "
        "state no visa sponsorship, a US-citizenship requirement or a clearance, say so in the brief: "
        "nothing is dropped for those reasons unless the brief asks. Then call "
        "brief_author(body_yaml=<the full YAML>, note='initial brief') to save it as a draft, "
        "then brief_compile_prepare(version=1) to turn it into enforceable rules, and brief_accept(version=1) "
        "once the user has read it and the compiled rules back and approved.\n\n"
        "A minimal valid brief, shape only (keep top-level keys as plain words, values may be lists, "
        "mappings or short sentences). Include only what the user actually said; leave out any section they "
        f"did not speak to, and never fill a <...> with a guess:\n\n{_EXAMPLE_BRIEF}"
    )


@mcp.tool()
def brief_author(body_yaml: str, note: str = "") -> str:
    """Save a COMPLETE, user-authored brief as a new draft version. Never activates it.

    `body_yaml` is YAML whose top-level keys are plain words (level, domain,
    location, immigration, interview, ...) and whose values are lists, mappings
    or short sentences, each section with a `rationale`. `brief_get` shows a
    minimal example when there is no brief yet. Prose or a list at the top
    level is refused.

    Use this for the very first brief (there is nothing yet to propose an
    edit against -- `brief_propose_edit` refuses without one) and for any
    wholesale rewrite the user dictated or fully approved themselves. It is
    also the ONLY way to record a change the user asked for directly:
    `brief_propose_edit` takes no diff from you and will not propose one
    without three dismissals citing the same reason, so a user's explicit
    "drop X" belongs here, as the whole YAML, not there.

    Never makes the version active by itself, and a draft is not yet usable:
    its clauses are prose until `brief_compile_prepare` /
    `brief_compile_record` turn them into the hard filters a search enforces.
    Read the saved YAML back to the user, call
    `brief_compile_prepare(version=<the version this returns>)`, then
    `brief_accept` once they explicitly approve it.
    """
    user_id = LOCAL_USER_ID
    try:
        saved = common._brief_service().save_new_version(user_id, body_yaml)
    except BriefError as exc:
        return f"Not saved: {exc}"
    note_suffix = f" ({note})" if note else ""
    return (
        f"saved as v{saved['version']} (not active){note_suffix}. Read it back to the user, then call "
        f"brief_compile_prepare(version={saved['version']}) to compile it into the rules a search enforces "
        f"-- brief_accept(version={saved['version']}) refuses an uncompiled draft."
    )


# How far back a brief-edit proposal may draw its evidence from. The same
# window `DiscoverRolesService.learning_signals` reports as
# `repeated_reasons_last_90_days`, and the one `brief.propose_diff`'s human
# template heading names ("DISMISSALS IN THE LAST 90 DAYS") -- so that heading
# is true of what the prompt is actually given.
_DISMISSAL_LOOKBACK_DAYS = 90

# Ceiling on how many dismissed roles are read to build that evidence. The
# threshold needs three citations of one reason, so this is only about not
# walking an unbounded inbox for a single tool call.
_DISMISSAL_ROLE_SCAN_LIMIT = 200


def _recent_dismissals(user_id: int) -> list[dict[str, Any]]:
    """The user's recent dismissals, one entry per (role, stated reason).

    Composed from the two accessors that already exist -- the dismissed inbox
    (`list_discovered_roles_for_user`) and each role's recorded decisions
    (`list_discovered_role_feedback_for_user`) -- rather than a new query, so
    the inbox state and the feedback rows this reads are the exact ones
    `discover_dismiss` wrote.

    Shaped for `BriefService`: `_qualifying_reason` groups on `reason` to
    apply `PROPOSAL_DISMISSAL_THRESHOLD`, and `_format_dismissals` quotes
    `company`/`title`/`reason`/`dismissed_at` into the prompt, which is what
    makes the proposal checkable against what the user actually said. One
    entry per reason, not per role: a dismissal citing two reasons is a
    citation of each.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=_DISMISSAL_LOOKBACK_DAYS)
    dismissals: list[dict[str, Any]] = []
    roles = list_discovered_roles_for_user(user_id, inbox_state="dismissed", limit=_DISMISSAL_ROLE_SCAN_LIMIT)
    for role in roles:
        events = list_discovered_role_feedback_for_user(user_id, int(role["id"]), limit=20)
        for event in events:
            if event.get("decision") != "not_relevant":
                continue
            created_at = str(event.get("created_at") or "")
            try:
                when = datetime.fromisoformat(created_at)
            except ValueError:
                # Cannot be asserted to fall inside the window the prompt's
                # heading claims, so it is left out rather than quoted under it.
                continue
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            if when < cutoff:
                continue
            for reason in event.get("reasons") or []:
                text = str(reason).strip()
                if not text:
                    continue
                dismissals.append(
                    {
                        "company": role.get("company"),
                        "title": role.get("job_title"),
                        "reason": text,
                        "dismissed_at": created_at,
                        "comment": event.get("comment"),
                    }
                )
    return dismissals


@mcp.tool()
def brief_propose_edit() -> str:
    """Render the brief-edit question for YOU to answer -- phase 1 of a TWO-CALL exchange.

    This is `fit_prepare`/`fit_record`'s shape, not a one-shot write: this
    call renders the `brief.propose_diff` prompt from the active brief and the
    user's own recent dismissals and stops; you answer it; then
    `brief_propose_edit_record(token=..., completion=...)` stores the result.
    Nothing is written by this call, ever.

    THE GATE, CHECKED HERE AND BEFORE ANY PROMPT IS RENDERED: a brief edit may
    only be proposed off three or more dismissals in the last 90 days citing
    the SAME reason (`BriefService.PROPOSAL_DISMISSAL_THRESHOLD`), and it must
    quote them -- the "no hidden personalization" rule means the user has to be able to check the
    reasoning against what they actually said. Below the threshold this
    returns, plainly, that there is not enough evidence yet and creates
    nothing. There is no way to pass a diff in by hand: for a wholesale
    rewrite the user dictated, use `brief_author`.

    Requires an active (accepted) brief to propose against -- if there is none
    yet, this refuses and points you at `brief_author` instead; there is
    nothing yet to diff. The dismissals come from the store, not from you:
    they are what `discover_dismiss` recorded, so give real reasons there.
    """
    user_id = LOCAL_USER_ID

    service = common._brief_service()
    active = service.get_active_brief(user_id)
    if active is None:
        return (
            "No active brief to propose a change against -- there is nothing yet to diff. Use "
            "brief_author(body_yaml=<the full YAML>) to write the first draft, then "
            "brief_accept(version=...) once the user approves it."
        )

    dismissals = _recent_dismissals(user_id)
    prepared = service.prepare_propose_brief_edit(active["body_yaml"], dismissals)
    if prepared is None:
        counts: dict[str, int] = {}
        for item in dismissals:
            counts[item["reason"]] = counts.get(item["reason"], 0) + 1
        top = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:5]
        observed = ", ".join(f"{reason!r} x{count}" for reason, count in top) or "none recorded"
        return (
            f"No proposal prepared, and nothing was created: no dismissal reason in the last "
            f"{_DISMISSAL_LOOKBACK_DAYS} days has the three citations a brief edit needs "
            f"(a change must be checkable against what the user said). "
            f"Reasons seen: {observed}. Dismiss more roles with real, repeatable reasons via "
            "discover_dismiss, or -- if the user has dictated a change themselves -- use "
            "brief_author with the full YAML."
        )

    rendered = common._render_prepared(prepared)
    if estimate_tokens(rendered) > TOKEN_CAP:
        # `prepare_propose_brief_edit` only ever formats the ONE qualifying
        # dismissal group, bounded by `_DISMISSAL_ROLE_SCAN_LIMIT`, so this is
        # not reachable with today's limits -- but the cap is a law of this
        # server, not a best effort, so it is checked rather than assumed.
        return (
            f"Refusing to return this: the prompt rendered to ~{estimate_tokens(rendered)} tokens, over "
            f"the ~{TOKEN_CAP}-token cap, and truncating the prompt you are meant to answer would drop "
            "dismissals off the end of the evidence. Nothing was created."
        )
    return rendered + (
        "\n\nAnswer the JSON shape above yourself -- `evidence` must quote the dismissals it rests "
        "on, or the proposal is refused -- then call brief_propose_edit_record(token=<prepare_token "
        "above>, completion=<your JSON answer>) to record it."
    )


@mcp.tool()
def brief_propose_edit_record(token: str, completion: str) -> str:
    """Store YOUR answer to `brief_propose_edit` as a reviewable proposal. Never writes a version.

    Phase 2 of the pair. Writes at most one `brief_edit_proposal` row against
    the active brief (`BriefService.record_brief_edit_proposal`); the active
    brief itself is completely untouched, and no brief version is created --
    that is `brief_adopt_proposal` + `brief_accept`, below.

    Refuses an uncited proposal: `has_proposal: true` with an empty `evidence`
    array is rejected and nothing is stored, the same all-or-nothing
    discipline `company_research_record` applies to an answer with no quote.
    `brief.propose_diff` rule 3 is "quote the dismissals", and a proposal the
    user cannot check against what they said is the hidden personalization
    this whole path exists to prevent.

    A completion that declines (`has_proposal: false`, which that prompt's
    rule 2 explicitly allows) is accepted and stores nothing -- that is a
    valid outcome, not an error.
    """
    user_id = LOCAL_USER_ID

    service = common._brief_service()
    active = service.get_active_brief(user_id)
    if active is None:
        return "No active brief to record a proposal against -- it was accepted or replaced since you asked."

    # Checked before `record_brief_edit_proposal`, which writes as soon as it
    # has validated the token: refusing afterwards would leave the uncited row
    # behind. `accept_completion` (inside that call) remains the authoritative
    # validator -- this only reads the payload it is about to be handed.
    try:
        preview = extract_json_response(completion)
    except Exception:
        preview = None
    if isinstance(preview, dict) and preview.get("has_proposal") and not (preview.get("evidence") or []):
        return (
            "Not recorded: this proposal has has_proposal=true but an empty `evidence` array -- "
            "a brief edit the user cannot check against their own dismissals is exactly what the "
            "no-hidden-personalization rule forbids (brief.propose_diff rule 3: quote the "
            "dismissals). Nothing was stored; re-answer with the dismissals it rests on."
        )

    try:
        proposal = service.record_brief_edit_proposal(token, completion, user_id=user_id, brief_id=active["id"])
    except CompletionInvalid as exc:
        return f"Not recorded: {exc}"
    except BriefError as exc:
        return f"Not recorded: {exc}"

    if proposal is None:
        return (
            "No proposal recorded: your answer declined to propose a change (has_proposal=false), "
            "which brief.propose_diff rule 2 allows. Nothing was written."
        )

    evidence = proposal.get("evidence") or []
    lines = [
        f"proposal [{proposal['id']}] against active brief v{active['version']}: "
        f"{proposal.get('rationale') or '(no rationale given)'}",
        "",
        f"diff:\n{proposal.get('diff_yaml')}",
        "",
        f"evidence ({len(evidence)} dismissal(s) quoted):",
    ]
    for item in evidence:
        if not isinstance(item, dict):
            lines.append(f"  - {item}")
            continue
        when = str(item.get("dismissed_at") or "").strip()
        suffix = f" ({when})" if when else ""
        lines.append(f"  - {item.get('role') or '(role not named)'}: {item.get('reason')}{suffix}")
    lines.append("")
    lines.append(
        "This does not change the active brief by itself. To adopt it: merge this diff into the "
        f"current YAML yourself, then call brief_adopt_proposal(proposal_id={proposal['id']}, "
        "merged_yaml=<the FULL merged YAML>), then brief_compile_prepare(version=<the new draft's version>), "
        "then brief_accept(version=<the new draft's version>)."
    )
    return "\n".join(lines)


@mcp.tool()
def brief_list_proposals(status: str = "") -> str:
    """List recorded brief-edit proposals -- how you find a `proposal_id` for `brief_adopt_proposal`.

    `status`: "proposed" (the default review queue -- nothing decided yet),
    "accepted", "rejected", or "" for every status. Needed whenever the
    proposal you want to adopt did not come from a
    `brief_propose_edit`/`brief_propose_edit_record` exchange earlier in THIS
    conversation -- e.g. one the automatic dismissal-pattern path recorded, or
    one from an earlier session.

    Prints each proposal's quoted `evidence` alongside its diff, not just the
    rationale: the dismissals a proposal rests on are the only way the user
    can check it, so a review queue that hides them is a review of nothing.
    """
    user_id = LOCAL_USER_ID

    normalized_status = status.strip().lower() or None
    proposals = common._brief_service().list_brief_proposals(user_id, status=normalized_status)
    if not proposals:
        return f"No proposals{f' with status {status!r}' if normalized_status else ''}."

    lines = [f"{len(proposals)} proposal(s){f' with status {status!r}' if normalized_status else ''}:"]
    for proposal in proposals:
        lines.append(
            f"  [{proposal['id']}] status={proposal['status']} against brief_id={proposal['brief_id']} "
            f"(created {proposal.get('created_at')}): {proposal.get('rationale') or '(no rationale given)'}"
        )
        diff_text = str(proposal.get("diff_yaml") or "").strip()
        if diff_text:
            lines.append("      diff:")
            lines.extend(f"      {line}" for line in diff_text.splitlines())
        evidence = proposal.get("evidence") or []
        if evidence:
            lines.append(f"      evidence ({len(evidence)} dismissal(s) quoted):")
            for item in evidence:
                if isinstance(item, dict):
                    lines.append(f"        - {item.get('role') or '(role not named)'}: {item.get('reason')}")
                else:
                    lines.append(f"        - {item}")
        else:
            lines.append("      evidence: none recorded (nothing to check this against)")
    return "\n".join(lines)


@mcp.tool()
def brief_adopt_proposal(proposal_id: int, merged_yaml: str) -> str:
    """Turn a recorded proposal into a new draft brief version. The ONLY tool that does this.

    This is the step `brief_propose_edit_record` describes but cannot itself
    perform: `merged_yaml` must be the FULL brief YAML with the proposal's
    diff already merged in and reviewed. Marks the proposal `accepted` and
    creates a new, unaccepted draft version from `merged_yaml` in one atomic
    step (`BriefService.accept_proposal`) -- the prior version is never
    touched. Still does NOT make the new version active by itself: call
    `brief_compile_prepare(version=<the version this returns>)` (the new
    draft has no compiled rules yet), then `brief_accept` once the user has
    read the new draft back and approved it. If you do not already have
    `proposal_id` in hand, call `brief_list_proposals` first.
    """
    user_id = LOCAL_USER_ID
    try:
        result = common._brief_service().accept_proposal(user_id, proposal_id, merged_yaml)
    except (BriefError, ValueError) as exc:
        return f"Not adopted: {exc}"

    proposal = result["proposal"]
    brief = result["brief"]
    return (
        f"proposal [{proposal['id']}] marked {proposal['status']}; merged into new draft v{brief['version']} "
        f"(not active yet). Read it back to the user, then call "
        f"brief_compile_prepare(version={brief['version']}) -- the new draft has no compiled rules yet, so "
        f"brief_accept(version={brief['version']}) would refuse it."
    )


@mcp.tool()
def brief_compile_prepare(version: int) -> str:
    """Render the brief-compile question for YOU to answer -- phase 1 of a TWO-CALL exchange.

    A saved draft is only prose until it is compiled: this is the step that
    turns the brief's clauses into the hard filters, locations, keywords and
    research questions `discover_search` actually enforces. Without it a brief
    can be accepted and then filter nothing, which is why `brief_accept`
    refuses an uncompiled version. Call this after `brief_author` (or
    `brief_adopt_proposal`) and before `brief_accept`.

    `version` names a DRAFT: an accepted version is immutable and cannot be
    compiled after the fact -- author a new version instead. This call renders
    the `brief.compile` prompt from that draft's YAML and stops; you answer it;
    then `brief_compile_record(token=..., completion=..., version=...)` stores
    the result on the draft. Nothing is written by this call.
    """
    user_id = LOCAL_USER_ID

    service = common._brief_service()
    row = service.get_brief_version(user_id, version)
    if row is None:
        return f"Not compiled: there is no brief v{version}. Use brief_author to save a draft first."
    if row.get("accepted_at"):
        return (
            f"Not compiled: brief v{version} is already accepted, and an accepted version is "
            "immutable -- its compiled rules cannot be changed. Author a new version with "
            "brief_author(body_yaml=<the full YAML>) and compile that one."
        )

    try:
        prepared = service.prepare_compile_brief(row["body_yaml"])
    except BriefError as exc:
        return f"Not compiled: {exc}"

    rendered = common._render_prepared(prepared)
    if estimate_tokens(rendered) > TOKEN_CAP:
        return (
            f"Refusing to return this: the compile prompt rendered to ~{estimate_tokens(rendered)} tokens, "
            f"over the ~{TOKEN_CAP}-token cap, and truncating a prompt you are meant to answer would "
            "drop clauses of the brief off the end. Nothing was written; shorten the brief and "
            "save it again with brief_author."
        )
    return rendered + (
        "\n\nAnswer the JSON shape above yourself, then call brief_compile_record(token=<prepare_token "
        f"above>, completion=<your JSON answer>, version={version}) to record it."
    )


@mcp.tool()
def brief_compile_record(token: str, completion: str, version: int) -> str:
    """Store YOUR answer to `brief_compile_prepare` on the draft. Never activates it.

    Phase 2 of the pair. Validates the completion against the `brief.compile`
    schema (a missing key is refused, not defaulted -- an empty criteria set
    would match everything) and persists the compiled rules onto brief
    `version`, which must still be an unaccepted draft. The reply reads the
    compiled hard filters back so the user can check them against what they
    meant before approving; `brief_accept(version=...)` is the next step.
    """
    user_id = LOCAL_USER_ID

    try:
        result = common._brief_service().record_compiled_brief(token, completion, user_id=user_id, version=version)
    except CompletionInvalid as exc:
        return f"Not compiled: {exc}"
    except BriefError as exc:
        return f"Not compiled: {exc}"
    except ValueError as exc:
        # `set_brief_criteria` refusing an unknown or already-accepted version.
        return f"Not compiled: {exc}"

    compiled = result["compiled"]
    hard_filters = [
        str(entry.get("clause") or "").strip() for entry in compiled.hard_filters if isinstance(entry, dict)
    ]
    lines = [
        f"compiled brief v{version} (still a draft, not active): {len(hard_filters)} hard filter(s), "
        f"{len(compiled.research_questions)} research question(s).",
        "",
        "hard filters -- a role breaking any of these is dropped from discover_search, citing the clause:",
    ]
    lines.extend(f"  - {clause}" for clause in hard_filters)
    if not hard_filters:
        lines.append("  (none -- this brief will filter nothing; check that is what the user meant)")
    lines.extend(
        [
            "",
            "derived search criteria:",
            f"  seniority: {compiled.seniority or 'any'}",
            f"  role_families: {', '.join(compiled.role_families) or '(none)'}",
            f"  remote_modes: {', '.join(compiled.remote_modes) or '(any)'}",
            f"  include_locations: {', '.join(compiled.include_locations) or '(none)'}",
            f"  exclude_locations: {', '.join(compiled.exclude_locations) or '(none)'}",
            f"  must_have_keywords: {', '.join(compiled.must_have_keywords) or '(none)'}",
            f"  avoid_keywords: {', '.join(compiled.avoid_keywords) or '(none)'}",
            f"  title_negative: {', '.join(compiled.title_negative) or '(none)'}",
            "",
            "Read these rules back to the user. Once they approve, call "
            f"brief_accept(version={version}); if they are wrong, fix the YAML with brief_author and "
            "compile the new version instead.",
        ]
    )
    return "\n".join(lines)


@mcp.tool()
def brief_accept(version: int) -> str:
    """Make a COMPILED draft brief version the active one. A brief is immutable once accepted -- this cannot undo.

    Refuses a version that was never compiled: an uncompiled brief has no
    rules for `discover_search` to enforce, so activating it would look like
    it worked and filter nothing. Call `brief_compile_prepare(version=...)`
    and `brief_compile_record` first.

    Call this only after the user has read the draft (from `brief_get`,
    `brief_author`, or `brief_adopt_proposal`'s response) and the compiled
    rules `brief_compile_record` printed, and explicitly approved them in the
    conversation -- never on the strength of your own judgement alone. Once
    accepted, a version never changes again; a further edit creates a new,
    higher version instead.
    """
    user_id = LOCAL_USER_ID
    service = common._brief_service()
    # Checked on the version row BEFORE `accept_version` stamps it: once
    # accepted a version is immutable, so an uncompiled one could never be
    # fixed afterwards. This is the single gate every path to an active brief
    # passes through.
    row = service.get_brief_version(user_id, version)
    if row is None:
        return f"Not accepted: there is no brief v{version}."
    if not row.get("derived_criteria"):
        return (
            f"Not accepted: brief v{version} has not been compiled, so it has no rules for a search to "
            f"enforce and accepting it would filter nothing -- and an accepted version can never be "
            f"compiled afterwards. Call brief_compile_prepare(version={version}) first, answer it, "
            f"record it with brief_compile_record, then call brief_accept(version={version}) again."
        )
    try:
        accepted = service.accept_version(user_id, version)
    except ValueError as exc:
        return f"Not accepted: {exc}"
    return f"brief v{accepted['version']} is now active (accepted {accepted.get('accepted_at')})."
