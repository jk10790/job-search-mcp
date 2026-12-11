"""Compact renderers for the `job-search` MCP server tools.

Every function here is pure: a dict (or a list of dicts) in, a string out. No
database, no network, no model call -- which is what makes these safe to unit
test directly against a synthetic catalog, and is why they were pulled out of
`mcp_discovery.py` rather than left as private helpers on the tool functions.

THE LAW THIS MODULE ENFORCES (see `mcp_discovery.py`'s own docstring for the
full statement of it): the server returns summaries, never corpora, and every
response stays under a soft token cap. Two mechanisms carry that:

1. `estimate_tokens` / `TOKEN_CAP` -- a cheap, conservative token budget.
2. `paginate_text_blocks` -- the one place truncation happens, and it never
   happens silently: a response that would exceed the cap is cut at a block
   boundary and says exactly how much was held back and what argument to pass
   to see the rest. A tool that swallows the tail with no way back is a wrong
   answer the calling model cannot detect -- that is
   the failure mode every renderer below is built to avoid.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------

# Soft cap every rendered tool response targets. "~25k tokens" per the plan;
# kept a little under that so the estimate's own slop (see `estimate_tokens`)
# doesn't push a response over the real limit a model would compute.
TOKEN_CAP = 22_000

# Reserved out of every pagination budget for the header line and the
# "N more, call again with offset=X" note itself -- both are appended AFTER
# `paginate_text_blocks` decides how many blocks fit, so without this margin
# a response could land a few dozen tokens over `max_tokens` once that note
# (which itself costs tokens) is added back on. Cheap insurance, not a fine
# calculation: the note is at most a couple hundred tokens.
_RESPONSE_OVERHEAD_MARGIN = 300

# Anthropic's own rule of thumb for a quick budget check, not a billing
# figure: ~4 characters per token for English prose. `estimate_tokens` is
# deliberately conservative (rounds up) -- the cost of overestimating a
# response's size is a page split one block earlier than strictly necessary;
# the cost of underestimating is a response that blows the cap. Pick the
# cheap mistake.
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """A cheap, conservative token estimate. Never exact -- good enough to
    keep a response inside the cap with margin, not to bill against."""
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def paginate_text_blocks(
    blocks: Sequence[str],
    *,
    offset: int = 0,
    max_tokens: int = TOKEN_CAP,
    sep: str = "\n",
) -> tuple[str, int, bool]:
    """Join `blocks[offset:]` up to `max_tokens`, announcing what was held back.

    Returns `(joined_text, next_offset, has_more)`. `next_offset` is the index
    of the first block NOT included -- pass it back as the caller's `offset`
    argument to fetch the next page. The first block past `offset` is always
    included even if it alone exceeds `max_tokens`: a single oversized block
    dropped entirely would be worse than one page running long, and a caller
    that asks for one specific item should get that item.

    `has_more` is `True` whenever blocks remain after the page returned --
    this is the flag every tool below uses to decide whether to print a
    "N more, call again with offset=X" line instead of just stopping.
    """
    included: list[str] = []
    used = 0
    idx = offset
    n = len(blocks)
    while idx < n:
        block = blocks[idx]
        block_tokens = estimate_tokens(block)
        if included and used + block_tokens > max_tokens:
            break
        included.append(block)
        used += block_tokens
        idx += 1
    return sep.join(included), idx, idx < n


def _more_note(total_remaining: int, next_offset: int, *, max_tokens: int, noun: str = "more") -> str:
    return (
        f"\n\n... {total_remaining} {noun} not shown (the response would exceed the "
        f"~{max_tokens}-token cap) -- call again with offset={next_offset} to continue."
    )


# ---------------------------------------------------------------------------
# Role list rendering
# ---------------------------------------------------------------------------


def role_line(role: dict[str, Any]) -> str:
    """One role as a handful of facts, never the job description.

    `role_detail` is the only place a full posting is meant to travel across
    this server -- see its own docstring. Adding a field here is fine as long
    as it is a fact ABOUT the posting (a score, a verdict, a date), never the
    posting's own text.
    """
    parts = [
        f"[role_id {role.get('id')}]",
        str(role.get("company") or "?"),
        "—",
        str(role.get("job_title") or "?"),
    ]
    facts = [
        str(role.get("remote_mode") or ""),
        str(role.get("posted_label") or ""),
        str(role.get("compensation") or ""),
        str(role.get("location") or "")[:60],
    ]
    detail = " · ".join(fact for fact in facts if fact)
    line = " ".join(parts)
    if detail:
        line += f"\n    {detail}"

    judgement: list[str] = []
    if role.get("fit_score") is not None:
        judgement.append(f"fit {role.get('fit_score')}")
    if role.get("triage_verdict"):
        judgement.append(f"triage {role.get('triage_verdict')}")
    if judgement:
        line += f"\n    {' · '.join(judgement)}"

    blockers = role.get("possible_blockers") or []
    if blockers:
        line += f"\n    blockers: {', '.join(str(item) for item in blockers)}"
    return line


def render_role_list(
    roles: list[dict[str, Any]],
    header: str,
    *,
    offset: int = 0,
    max_tokens: int = TOKEN_CAP,
) -> str:
    """The whole result set for a listing/search tool, one compact line per role.

    `offset` pages through an already-fetched `roles` list -- it does not
    reach further into storage than the caller already did (see
    `discover_list`'s docstring for the honest limit on how far that goes
    today). Kept as the extraction of the original `_render` helper: calling
    this with just `(roles, header)` on a list that fits in one page is
    byte-identical to what that helper produced.
    """
    if not roles:
        return f"{header}: none."
    lines = [role_line(role) for role in roles]
    body, next_offset, has_more = paginate_text_blocks(
        lines, offset=offset, max_tokens=max(1, max_tokens - _RESPONSE_OVERHEAD_MARGIN)
    )
    rendered = f"{header} ({len(roles)}):\n\n{body}"
    if has_more:
        rendered += _more_note(len(roles) - next_offset, next_offset, max_tokens=max_tokens, noun="roles")
    return rendered


# ---------------------------------------------------------------------------
# Role detail rendering -- the one place a full posting may travel
# ---------------------------------------------------------------------------


def sponsorship_summary(company: Any, period: str = "") -> str:
    """One deterministic line on what a company's Labor Dept filings say, "" when it is not catalogued.

    `company` is a `TrackedCompany` (or None). Display only: nothing here feeds
    the fit score or the ranking.
    """
    if company is None:
        return ""
    h1b, perm = company.h1b_filings, company.perm_filings
    if h1b is None and perm is None:
        if company.sponsorship_policy == "yes":
            return "sponsorship: marked as a sponsor, but no recent Labor Dept filings matched; ask the employer."
        return "sponsorship: no Labor Dept filings matched; ask the employer."
    h1b, perm = h1b or 0, perm or 0
    source = f"US Labor Dept, {period}" if period else "US Labor Dept"
    return f"sponsorship ({source}): {h1b} H-1B filings, {perm} green card (PERM) certifications."


def render_role_detail(
    role: dict[str, Any],
    *,
    freshness_summary: Optional[str] = None,
    sponsorship_line: Optional[str] = None,
    text_offset: int = 0,
    max_chars: int = 20_000,
) -> str:
    """Full detail for one role, windowed rather than silently cut.

    The header (company, title, location, ...) is repeated on every page so a
    reader landing on page 2 alone still knows what they are looking at.
    `max_chars` is a character budget, not a token one, because job
    descriptions are read by a human as much as a model and a character
    window is the honest unit for "how far into this posting am I".
    """
    fields = [
        ("company", role.get("company")),
        ("title", role.get("job_title")),
        ("location", role.get("location")),
        ("remote", role.get("remote_mode")),
        ("posted", role.get("posted_label")),
        ("compensation", role.get("compensation")),
        ("apply", role.get("apply_url") or role.get("canonical_url")),
        ("state", role.get("inbox_state")),
        ("rank_score", role.get("rank_score")),
        ("triage", role.get("triage_verdict")),
        ("triage_reason", role.get("triage_reason")),
        ("triage_quote", role.get("triage_quote")),
        ("triage_brief", f"brief v{role.get('brief_version')}" if role.get("brief_version") is not None else None),
        ("blockers", ", ".join(str(item) for item in (role.get("possible_blockers") or []))),
    ]
    head = "\n".join(f"{name}: {value}" for name, value in fields if value not in (None, ""))
    if freshness_summary:
        head += f"\nfreshness: {freshness_summary}"
    if sponsorship_line:
        head += f"\n{sponsorship_line}"

    raw_text = role.get("raw_text") or "(none captured)"
    window = raw_text[text_offset : text_offset + max_chars]
    remaining = max(0, len(raw_text) - (text_offset + len(window)))

    parts = [head, "--- job description ---", window]
    if remaining:
        next_offset = text_offset + len(window)
        parts.append(
            f"[{remaining} more characters not shown -- call role_detail again with "
            f"text_offset={next_offset} to continue reading]"
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# compare_roles -- pure formatting over already-stored verdicts, no model call
# ---------------------------------------------------------------------------


COMPARE_TABLE_HEADER = "role | fit | triage | freshness"


def compare_row_block(row: dict[str, Any]) -> str:
    """One role's line in `compare_roles`' table -- the unit `paginate_text_blocks` pages over.

    `row`: `role_id`, `company`, `job_title`, and optionally `fit`
    (`{"score", "should_apply"}`), `triage` (`{"verdict", "reason"}`),
    `freshness_summary`. A role with no fit or triage recorded says exactly
    that (`"not evaluated"` / `"not triaged"`) rather than inventing a
    verdict -- the one hard rule `compare_roles` exists to satisfy (no invented verdicts, ever).
    """
    role_id = row.get("role_id")
    label = f"[role_id {role_id}] {row.get('company') or '?'} — {row.get('job_title') or '?'}"

    fit = row.get("fit")
    if fit and fit.get("score") is not None:
        apply_note = "apply" if fit.get("should_apply") else "pass"
        fit_cell = f"{fit['score']}/10 ({apply_note})"
    else:
        fit_cell = "not evaluated"

    triage = row.get("triage")
    if triage and triage.get("verdict"):
        triage_cell = triage["verdict"]
        if triage.get("reason"):
            triage_cell += f" -- {triage['reason']}"
    else:
        triage_cell = "not triaged"

    freshness_cell = row.get("freshness_summary") or "no sighting history"

    return f"{label}\n    fit: {fit_cell}\n    triage: {triage_cell}\n    freshness: {freshness_cell}"


# There is deliberately no `render_compare_table(rows)` here. One existed,
# with no caller: `compare_roles` builds its own page from
# `COMPARE_TABLE_HEADER` + `compare_row_block` through
# `paginate_text_blocks`, because an unpaginated whole-table renderer is the
# one thing this module exists to prevent -- its own docstring had to carve
# out "call this directly only when the whole set is known to be small",
# which is a condition no caller can check and a test does not need. Deleted
# rather than given a caller: adding one would mean a second rendering of the
# same table that does not obey the cap, and the two would drift.


# ---------------------------------------------------------------------------
# company_add / resolve_company
# ---------------------------------------------------------------------------


def render_resolution(name: str, resolved: bool, attempts: list[dict[str, Any]], company: Optional[dict[str, Any]] = None) -> str:
    """`company_add`'s result -- on failure, what was tried, so the session can try a better URL."""
    if resolved and company:
        return (
            f"resolved '{name}' -> {company.get('provider')} board\n"
            f"careers_url: {company.get('careers_url')}\n"
            f"api_url: {company.get('api_url')}\n"
            f"added_by: {company.get('added_by')}"
        )
    lines = [f"could not resolve '{name}' to a public ATS board. Tried:"]
    for attempt in attempts:
        status = "ok" if attempt.get("ok") else "miss"
        lines.append(f"  [{status}] {attempt.get('provider')}: {attempt.get('url')} ({attempt.get('reason')})")
    if not attempts:
        lines.append("  (nothing to try -- no name or URL given)")
    lines.append(
        "Supply a careers page or ATS board URL directly (e.g. https://job-boards.greenhouse.io/<token>) "
        "and call company_add again -- a URL is checked with ats_provider.detect_api instead of guessed tokens."
    )
    return "\n".join(lines)
