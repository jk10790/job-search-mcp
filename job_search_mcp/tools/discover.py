"""Tools that search roles, show them, and record decisions about them."""

from __future__ import annotations

import re
from typing import Optional


from .. import report
from ..config import settings
from ..services.discover_roles_service import DiscoverConfigError, DiscoverSearchCriteria
from ..services.discovery.freshness import compute_freshness_for_roles
from ..services.discovery.source_catalog import load_source_catalog
from ..storage.user_store import (
    LOCAL_USER_ID,
)
from ..tool_rendering import (
    render_role_detail,
    render_role_list,
)
from . import common
from .app import mcp


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


@mcp.tool()
def discover_status() -> str:
    """Check before a sweep: is discovery configured, how big is the catalog, is there a brief yet.

    Call this first in a new session, or whenever `discover_search` behaves
    unexpectedly (empty results, a `Discovery not available` error) -- it is
    the cheapest possible call (no search, no model, one small query) and
    tells you whether the problem is configuration rather than criteria.
    Also reports the active search brief's version (see `brief_get`) and
    a best-effort "last sweep" time, so you know whether to expect a cold,
    slower run from `discover_search` or a cached one.
    """
    user_id = LOCAL_USER_ID

    service = common._service()
    status = service.get_status()
    lines = [
        f"enabled: {status['enabled']}",
        f"provider: {status['provider']}",
        f"user_id: {user_id}",
    ]
    if status.get("reason"):
        lines.append(f"reason: {status['reason']}")

    provider = service.provider
    if provider is not None and getattr(provider, "catalog", None) is not None:
        catalog = provider.catalog
        companies = catalog.supported_companies()
        sponsors = sum(1 for company in catalog.tracked_companies if company.sponsorship_policy == "yes")
        # `provider.catalog` is already the merged catalog (curated YAML plus
        # the companies table's resolved boards), so this count is what a
        # search actually polls.
        added = len(companies) - len(load_source_catalog().supported_companies())
        lines.append(
            f"catalog: {len(companies)} companies ({max(added, 0)} added via company_add), "
            f"{sponsors} confirmed sponsors"
        )

    brief = common._brief_service().get_active_brief(user_id)
    if brief:
        lines.append(f"brief: v{brief['version']} active (accepted {brief.get('accepted_at')})")
    else:
        lines.append("brief: none accepted yet -- call brief_get()")

    lines.append(f"last inbox change: {common._last_sweep_at(user_id) or 'no roles recorded yet'}")

    try:
        analytics = service.get_analytics(user_id)
        funnel = analytics["funnel"]
        lines.append(
            f"inbox: {funnel['discovered_roles']} roles saved, {funnel['shortlisted_roles']} shortlisted, "
            f"{funnel['fit_evaluated_roles']} fit-evaluated"
        )
    except Exception:
        pass

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Universe: search, list, role detail
# ---------------------------------------------------------------------------


@mcp.tool()
def discover_search(
    search_intent: str = "",
    role_families: Optional[list[str]] = None,
    seniority: str = "any",
    remote_modes: Optional[list[str]] = None,
    include_locations: Optional[list[str]] = None,
    exclude_locations: Optional[list[str]] = None,
    must_have_keywords: Optional[list[str]] = None,
    avoid_keywords: Optional[list[str]] = None,
    prefer_visa_sponsorship: bool = False,
    refresh: bool = False,
) -> str:
    """Search the tracked company catalog (Tier A) for roles and save them to the inbox.

    Runs entirely on public ATS feeds with no model calls. A cold run over the
    whole catalog takes around a minute; results are cached after that, and
    `refresh` forces the feeds to be re-fetched. Prefer running `plan_search`
    first when you have not already read the user's search brief this
    session -- it tells you what this call would search and lets the user
    correct it in one sentence before anything is fetched; call this
    directly once you already know the criteria (e.g. re-running the same
    search, or a narrow one-off lookup).

    Results are capped server-side (`settings.discover_max_display_results`,
    typically 20) and every result is also saved to the inbox regardless of
    the cap -- use `discover_list` afterwards to see more of what was saved.
    This tool covers Tier A (and Tier A only): it does not search Indeed,
    Dice, or the open web -- for those, search with your own tools and hand
    results to `ingest_posting` / `company_add`.

    role_families: software_engineering, platform_infrastructure, data_ml_ai,
    applied_ai_llmops, product_technical_product, solutions_customer_engineering.
    seniority: any, junior, mid, senior, staff, principal, manager, director.
    remote_modes: remote, hybrid, onsite.
    """
    user_id = LOCAL_USER_ID

    criteria = DiscoverSearchCriteria(
        search_intent=search_intent,
        role_families=role_families or [],
        seniority=seniority,
        remote_modes=remote_modes or [],
        include_locations=include_locations or [],
        exclude_locations=exclude_locations or [],
        must_have_keywords=must_have_keywords or [],
        avoid_keywords=avoid_keywords or [],
        prefer_visa_sponsorship=prefer_visa_sponsorship,
        page_size=settings.discover_max_display_results,
        refresh=refresh,
    )
    # The accepted brief's hard filters are enforced on the sweep, so a clause
    # the user wrote ("no hybrid", "staff or above") actually removes roles
    # instead of only shaping the query. None when no brief is accepted yet, or
    # when one was accepted before the compile step ran.
    compiled = common._brief_service().get_active_compiled(user_id)
    try:
        result = common._service().search_roles(user_id, criteria, compiled_brief=compiled)
    except DiscoverConfigError as exc:
        return f"Discovery not available: {exc}"
    except ValueError as exc:
        return f"Bad criteria: {exc}"

    roles = result.get("roles") or []
    warnings = result.get("warnings") or []
    header = f"Found {len(roles)} roles (source: {result.get('result_source')})"
    rendered = render_role_list(roles, header)
    if warnings:
        rendered += "\n\nwarnings: " + "; ".join(str(item) for item in warnings)
    return common.with_report(
        rendered,
        "search.html",
        lambda: report.search_report(roles, "Search results", [header, _brief_fact(user_id)], warnings),
    )


def _brief_fact(user_id: int) -> str:
    brief = common._brief_service().get_active_brief(user_id)
    return f"brief v{brief['version']}" if brief else "no accepted brief"


_OFFSET_NOTE_RE = re.compile(r"call again with offset=(\d+)")


def _shift_offset_note(rendered: str, base_offset: int) -> str:
    """Rebase a `render_role_list`/`paginate_text_blocks` "call again with offset=N" note.

    `render_role_list` speaks in offsets local to whatever `roles` list it was
    handed; `discover_list` below hands it one already-paged window fetched
    at `base_offset` (see `list_discovered_roles_for_user`'s new `offset`
    param). Left un-rebased, a caller that dutifully followed a page-2 note
    from a page-3 response would jump BACKWARDS to a within-page index
    instead of the actual next row in the inbox -- this adds `base_offset`
    back in so the number in the note is always a valid `discover_list(offset=...)`
    argument, not a local one that only made sense before this page was sliced.
    """
    if base_offset <= 0:
        return rendered
    return _OFFSET_NOTE_RE.sub(lambda m: f"call again with offset={base_offset + int(m.group(1))}", rendered)


@mcp.tool()
def discover_list(inbox_state: str = "active", search: str = "", limit: int = 40, offset: int = 0) -> str:
    """List saved roles from the inbox -- the default way to see what a sweep already found.

    Prefer this over `discover_search` when you just want to re-read what is
    already saved (no fetch, no ranking, effectively free); prefer
    `discover_search` when you want the feeds re-polled. inbox_state: active
    (discovered + shortlisted), shortlisted, dismissed, or all.

    `limit` is capped at 100 per call, but `offset` is a real pagination
    cursor into the store (`list_discovered_roles_for_user`'s `OFFSET`) -- it
    reaches every saved role, not just the top 100. When a page comes back
    completely full (exactly `limit` roles), there may be more behind it;
    this appends a note suggesting `offset + limit` for the next call rather
    than asserting more roles definitely exist (the store is not asked for a
    total count, so this is a heuristic, not a guarantee, and is only ever
    "there may be more", never a promise of exactly how many).
    """
    user_id = LOCAL_USER_ID
    capped_limit = max(1, min(int(limit), 100))
    safe_offset = max(0, int(offset))
    try:
        roles = common._service().list_roles(
            user_id,
            inbox_state=inbox_state,
            search=search or None,
            limit=capped_limit,
            offset=safe_offset,
        )
    except ValueError as exc:
        return f"Bad request: {exc}"

    rendered = _shift_offset_note(render_role_list(roles, f"{inbox_state} roles"), safe_offset)
    if len(roles) == capped_limit and "call again with offset=" not in rendered:
        rendered += (
            f"\n\nThis page is full ({capped_limit} roles) -- there may be more; call discover_list "
            f"again with offset={safe_offset + capped_limit} to check."
        )
    return common.with_report(
        rendered,
        "search.html",
        lambda: report.search_report(
            roles, f"Saved roles: {inbox_state}", [f"{len(roles)} roles from offset {safe_offset}", _brief_fact(user_id)]
        ),
    )


@mcp.tool()
def discover_role(role_id: int, text_offset: int = 0) -> str:
    """Full detail for one role, including the complete job description and freshness evidence.

    The ONLY tool in this server that returns a whole posting -- that is the
    expensive part, so read one deliberately here rather than pulling the
    feed into context via `discover_list`. Also includes a freshness summary
    (age, repost count, near-identical open reqs, whether the text changed
    without the posted date moving -- see `job_search_mcp/services/discovery/
    freshness.py`) as EVIDENCE, never a verdict: this tool will never say a
    posting "is a ghost job", only what was observed. Decide that yourself.

    If the job description is long, it is windowed rather than silently cut
    -- a trailing note tells you how many characters remain and what
    `text_offset` to pass to keep reading; most postings fit in one page.
    """
    user_id = LOCAL_USER_ID
    role = common._service().get_role_detail(user_id, role_id)
    if not role:
        return f"No role {role_id}."

    freshness_summary = None
    try:
        evidence_by_role = compute_freshness_for_roles([role])
        evidence = evidence_by_role.get(int(role_id))
        if evidence:
            freshness_summary = evidence.get("summary")
    except Exception:
        freshness_summary = None
    freshness_summary = freshness_summary or "no sighting history recorded for this role yet"

    return render_role_detail(
        role,
        freshness_summary=freshness_summary,
        sponsorship_line=common._sponsorship_line(role.get("company")),
        text_offset=max(0, int(text_offset)),
    )


@mcp.tool()
def discover_shortlist(role_id: int, comment: str = "") -> str:
    """Mark a role as shortlisted. The decision is remembered across sessions."""
    user_id = LOCAL_USER_ID
    role = common._service().shortlist_role(user_id, role_id, comment=comment or None)
    return f"shortlisted [{role_id}] {role.get('company')} — {role.get('job_title')}" if role else f"No role {role_id}."


@mcp.tool()
def discover_dismiss(role_id: int, reasons: Optional[list[str]] = None, comment: str = "") -> str:
    """Dismiss a role. Give real reasons -- repeated ones become the evidence for a brief edit proposal.

    Prefer citing a reason that matches something the search brief could
    actually express (level, domain, location, sponsorship, interview
    format) over a generic one; the reasons recorded here are the ONLY
    evidence `brief_propose_edit` can draw on, and it refuses to propose
    anything until three or more of them cite the same reason -- a vague
    reason is a dismissal that can never become a brief change.
    """
    user_id = LOCAL_USER_ID
    role = common._service().dismiss_role(user_id, role_id, reasons=reasons or [], comment=comment or None)
    return f"dismissed [{role_id}] {role.get('company')} — {role.get('job_title')}" if role else f"No role {role_id}."


@mcp.tool()
def discover_open_in_tailor(role_id: int) -> str:
    """Hand a role to the LEGACY tailoring flow, returning its seed payload.

    Prefer `tailor_start` instead: it drives the actual tailor pipeline
    through the resumable spine and hands back a reviewable draft, whereas
    this tool only marks the role opened and returns raw fields (company,
    title, JD text, ...) for a caller building its own request by hand. Kept
    for callers that still want that seed payload directly rather than a
    pipeline run.
    """
    user_id = LOCAL_USER_ID
    try:
        seed = common._service().open_in_tailor(user_id, role_id)["discover_seed"]
    except KeyError:
        return f"No role {role_id}."
    except PermissionError as exc:
        return str(exc)
    return "\n".join(
        f"{name}: {value}" for name, value in seed.items() if name != "jd_text" and value not in (None, "")
    )
