"""Tools that add companies, ingest postings found elsewhere, and research companies."""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import asdict
from html import unescape
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from ..config import settings
from ..llm.session_executor import CompletionInvalid, accept_completion, prepare_task
from ..services.brief_service import stated_exclusions
from ..services.discovery.posting_filters import POSTING_EXCLUSIONS
from ..services.discovery.company_resolver import resolve_company
from ..services.discovery.job_api_provider import PostingFetchBlocked, fetch_posting_html
from ..services.discovery.job_api_provider import ingest_posting as fetch_and_normalize_posting
from ..services.discovery.job_api_provider import (
    hydrate_stub_body,
    is_out_of_scope_url,
    normalize_dice_job,
    normalize_indeed_job,
    parse_indeed_markdown,
)
from ..services.discovery.posting_extractor import normalize_url, relative_posted_label
from ..services.discovery.role_families import classify_archetype
from ..storage.user_store import (
    LOCAL_USER_ID,
    get_company,
    list_company_evidence,
    record_company_evidence,
    record_role_sighting,
    save_or_merge_discovered_role_for_user,
    upsert_company,
)
from ..tool_rendering import (
    TOKEN_CAP,
    paginate_text_blocks,
    render_resolution,
    role_line,
)
from . import common
from .app import mcp


# ---------------------------------------------------------------------------
# Universe growth: company_add, ingest_posting, web_research
# ---------------------------------------------------------------------------


@mcp.tool()
def company_add(name_or_url: str) -> str:
    """Resolve a company to a public ATS board and add it to the tracked catalog, permanently.

    This is how the tracked-company universe grows: once resolved, the
    company is polled by every later `discover_search` like any other
    tracked company -- growing the catalog is a one-time cost that pays off
    on every sweep after. (A name that matches a curated entry, or a board
    already tracked, adds nothing new to a search.) Prefer passing a URL (a careers page, or a direct
    ATS board link) over a bare name when you have one: a URL is checked
    deterministically against known ATS patterns, while a bare name requires
    guessing board tokens and can miss. On failure this returns every
    provider and URL it tried -- use that to supply a better URL rather than
    calling this again with the same bare name.
    """

    result = resolve_company(name_or_url, added_by="session")
    attempts = [asdict(attempt) for attempt in result.attempts]
    return render_resolution(result.name, result.resolved, attempts, result.company)


def _no_body_refusal(
    stub: dict[str, Any],
    body_chars: int,
    *,
    body_was_fetched: bool,
    fetch_note: Optional[str] = None,
) -> str:
    """The message for a stub whose body the guardrails cannot read.

    A posting whose body is missing or near-empty has not passed the
    clearance/citizenship exclusions -- `blocking_body_matches` returned no
    blockers because there was no text to match, which is indistinguishable
    from a clean posting. Saving it would put an unfiltered row in the inbox,
    so it is refused and the session is told how to get a real body instead.

    The route out depends on what was already tried, because advice that
    cannot work is worse than none: a page this server already fetched will
    not fetch better the second time.
    """
    title = stub.get("title") or "this job"
    company = stub.get("company") or "an unknown company"
    url = str(stub.get("url") or "")
    threshold = settings.discover_min_extracted_text_chars
    careers_route = (
        f"Find the posting on the employer's own careers page and call ingest_posting on that URL, or "
        f"call company_add('{company}') and let the ATS sweep pick it up."
    )
    if body_was_fetched:
        route = (
            "The page was fetched and parsed to this little text, so fetching it again will not help -- "
            "it may render its description with JavaScript, or be a listing page rather than one posting. "
            f"{careers_route}"
        )
    elif fetch_note:
        route = f"Hydrating the body was attempted and did not help: {fetch_note}. {careers_route}"
    elif url and not is_out_of_scope_url(url):
        route = f"Call ingest_posting({url}) instead -- that fetches the page so the guardrails actually run."
    elif url:
        route = (
            f"ingest_posting cannot fetch {urlparse(url).netloc.lower()} either (it is out of scope), so use this "
            f"only as a lead: call company_add('{company}') and let the ATS sweep pick the posting up, or find the "
            "posting on the employer's own careers page and ingest_posting that URL."
        )
    else:
        route = (
            "This payload carries no posting URL at all, so there is nothing to fetch -- treat it as a lead: "
            f"call company_add('{company}')."
        )
    return (
        f"Refused to save '{title}' at {company}: no posting body to filter "
        f"({body_chars} chars, need {threshold}) -- the brief's exclusions cannot run on it. "
        f"Not saved. {route}"
    )


def _finalize_ingested_stub(
    user_id: int,
    stub: dict,
    *,
    sighting_source: str,
    url_fallback: str = "",
    body_was_fetched: bool = False,
    fetch_note: Optional[str] = None,
) -> str:
    """Shared guardrail + persistence path for every posting-shaped stub this server ingests.

    `ingest_posting` (Tier C, one URL the session found) and `ingest_jobs`
    (Tier B, a job dict the session already pulled from the Indeed/Dice MCP)
    both normalize into the identical `ats_provider.normalize_stub` field set
    -- this is the ONE place that then runs the minimum-body floor and the
    brief's posting exclusions and writes the
    result, so a Tier B or Tier C posting can never quietly skip a check a
    Tier A (ATS sweep) posting would have been held to. Neither caller should
    reimplement any of this; if a guardrail needs to change, it changes once,
    here.

    THE ORDER MATTERS: the body floor runs BEFORE the guardrails, because the
    guardrails on near-empty text report no blockers -- which is
    indistinguishable from a clean posting, and would save the row as though
    it had been filtered. `settings.discover_min_extracted_text_chars` is the
    same threshold on every ingest path; `body_was_fetched` and `fetch_note`
    only change what the refusal advises the session to do next (see
    `_no_body_refusal`), never whether it refuses.

    `req_id` -- when the caller's stub carries one (schema.org JSON-LD for
    Tier C, a payload field for Tier B) -- is threaded into the `role_sightings`
    row (`record_role_sighting` below), the same way an ATS-swept posting's
    `req_id` is. It does NOT go on the saved role itself: `discovered_roles`
    has no `req_id` column, because a req_id varies per sighting, not per
    role -- `role_sightings` is its correct and only home.
    """
    if not stub.get("title") or not stub.get("company"):
        return (
            "Could not save: missing a job title or a company -- not saved. This usually means the "
            "payload is incomplete, or is a listing/search result rather than one specific posting."
        )

    body_chars = len((stub.get("description_text") or "").strip())
    if body_chars < settings.discover_min_extracted_text_chars:
        return _no_body_refusal(stub, body_chars, body_was_fetched=body_was_fetched, fetch_note=fetch_note)

    compiled = common._brief_service().get_active_compiled(user_id)
    if compiled is not None:
        stated = stated_exclusions(compiled, str(stub.get("title") or ""), str(stub.get("description_text") or ""))
        if stated:
            labels = ", ".join(POSTING_EXCLUSIONS[name].label for name in stated)
            return (
                f"Refused to save '{stub.get('title')}' at {stub.get('company')}: your brief excludes "
                f"postings that state {labels}. Not saved."
            )

    description_text = stub.get("description_text") or ""
    canonical_url = normalize_url(stub.get("url") or url_fallback)
    raw_text_hash = hashlib.sha256(description_text.encode("utf-8")).hexdigest() if description_text else None
    req_id = stub.get("req_id")

    payload = {
        "canonical_url": canonical_url,
        "source_urls": [canonical_url],
        "source_domain": stub.get("source_domain") or urlparse(canonical_url).netloc.lower(),
        "company": stub.get("company") or "",
        "job_title": stub.get("title") or "",
        "matched_title_variant": None,
        "location": stub.get("location") or "",
        "remote_mode": stub.get("declared_remote_mode") or "unknown",
        "employment_type": stub.get("employment_type") or "unknown",
        "apply_url": stub.get("apply_url") or canonical_url,
        "posted_at": stub.get("posted_at"),
        "posted_label": relative_posted_label(stub.get("posted_at")) or "Date unavailable",
        "date_confidence": "provider" if stub.get("posted_at") else "unknown",
        "archetype": classify_archetype(stub.get("title") or "", description_text),
        "extraction_confidence": 0.5 if description_text else 0.3,
        "raw_text": description_text,
        "raw_text_hash": raw_text_hash,
        "source_quality": stub.get("source_quality") or "session_ingest",
        "compensation": stub.get("compensation"),
        # req_id belongs to the sighting (role_sightings.req_id below), not the
        # role: it varies per sighting, and discovered_roles has no req_id column
        # to receive it -- a key here would be silently discarded.
    }
    saved = save_or_merge_discovered_role_for_user(user_id, payload)
    try:
        record_role_sighting(saved["id"], sighting_source, body_hash=raw_text_hash, req_id=req_id)
    except Exception:
        pass  # a role the store just accepted is the product working; a sighting failure must not undo that

    return f"ingested [{saved['id']}]\n{role_line(saved)}"


@mcp.tool()
def ingest_posting(url: str) -> str:
    """Fetch one job posting URL you already found (your own search, not this server's) and save it.

    This server has no web search -- see `web_research`'s docstring for the
    full division of labour. Use this once you already have a specific
    posting URL: it fetches the page (public GET only, respecting
    robots.txt -- refuses login-gated hosts outright), parses it, runs the
    same hard body guardrails (clearance/citizenship exclusions) the ATS
    sweep runs, and saves it to the inbox alongside catalog results. Refuses
    to save -- clearly saying why -- rather than silently skipping a
    guardrail a catalog posting would have been held to.

    A page that parses to under `settings.discover_min_extracted_text_chars`
    is refused too, the same floor `ingest_jobs` applies: guardrails that had
    nothing to read have not passed anything, whichever tier the stub came
    from. That usually means the page renders its description with JavaScript,
    or is a listing page rather than one posting.

    For payloads you already have in hand from the Indeed or Dice MCP (rather
    than a URL you still need to fetch), use `ingest_jobs` instead -- same
    guardrails, same persistence path, different entry point. Note that an
    Indeed result gives you only a `to.indeed.com` redirect and no body, and
    `indeed.com` is out of scope for fetching, so this tool cannot hydrate
    one: turn an Indeed lead into a posting via the employer's own careers
    page (`company_add`, or an `ingest_posting` on that page's posting URL).
    """
    user_id = LOCAL_USER_ID

    try:
        stub = fetch_and_normalize_posting(url, user_id=user_id)
    except PostingFetchBlocked as exc:
        return f"Refused: {exc}"
    except requests.RequestException as exc:
        return f"Fetch failed: {exc}"
    except Exception as exc:  # an unexpected page shape shouldn't crash the tool call
        return f"Could not parse {url} as a job posting: {exc}"

    if not stub.get("title") or not stub.get("company"):
        return (
            f"Fetched {url} but could not find both a job title and a company on the page -- not saved. "
            "This usually means the URL is a listing/search page rather than one specific posting."
        )

    return _finalize_ingested_stub(
        user_id,
        stub,
        sighting_source="session_ingest",
        url_fallback=url,
        # This stub's body IS the fetched page, so a refusal below the floor
        # must not advise fetching it again.
        body_was_fetched=True,
    )


_TIER_B_NORMALIZERS = {
    "indeed": normalize_indeed_job,
    "dice": normalize_dice_job,
}


def _tier_b_payloads(source: str, jobs: Any) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Whatever the session pasted from an Indeed/Dice MCP call, as a list of job dicts.

    The two MCPs return genuinely different things (both verified live on
    2026-09-08), so this accepts both rather than pretending one shape:

    * Dice returns JSON -- either the whole `{"data": [...], "metadata": {...}}`
      envelope or the `data` list, both accepted here.
    * Indeed returns ONE markdown string covering every result, which
      `parse_indeed_markdown` splits into per-job dicts. A list of such
      strings (one search per element) is accepted too.

    Returns `(payloads, error)`; `error` is a message for the session when the
    argument is not something either MCP produces.
    """
    if isinstance(jobs, str):
        if source == "indeed":
            return parse_indeed_markdown(jobs), None
        return [], (
            "The Dice MCP returns JSON, not text -- pass its job objects (the `data` list, or the "
            "whole response) rather than a string."
        )
    if isinstance(jobs, dict):
        # The Dice envelope, handed over whole.
        data = jobs.get("data")
        if isinstance(data, list):
            return [job for job in data if isinstance(job, dict)], None
        return [jobs], None
    if isinstance(jobs, list):
        payloads: list[dict[str, Any]] = []
        for entry in jobs:
            if isinstance(entry, dict):
                payloads.append(entry)
            elif isinstance(entry, str) and source == "indeed":
                payloads.extend(parse_indeed_markdown(entry))
        return payloads, None
    return [], f"Could not read `jobs` of type {type(jobs).__name__} -- pass the MCP result as-is."


@mcp.tool()
def ingest_jobs(source: str, jobs: Any) -> str:
    """Hand this server one or more Tier B job payloads YOU already got from the Indeed or Dice MCP.

    This server has no Indeed/Dice access of its own: Tier B is session-driven
    exactly like Tier C ingest (see `web_research`'s docstring for the same
    division of labour applied to research) -- call `search_jobs` on the
    Indeed or Dice MCP yourself, under your own subscription, then hand the
    result here as-is, plus which MCP it came from (`source`).

    WHAT TO PASS (both shapes verified against live MCP calls, 2026-09-08 --
    the two are not alike, and this tool accepts each in its own form):

    * `source="dice"`: Dice returns JSON. Pass its job objects -- the `data`
      list, or the whole `{"data": [...], "metadata": {...}}` response.
    * `source="indeed"`: Indeed returns ONE markdown string for the whole
      result set. Pass that string exactly as it came back; it is parsed here
      (`job_api_provider.parse_indeed_markdown`).

    Each payload is reshaped by `normalize_indeed_job` / `normalize_dice_job`
    into the same stub shape `ats_provider.normalize_stub` produces, then run
    through the IDENTICAL guardrail and persistence path `ingest_posting`
    uses (`_finalize_ingested_stub`): same title/company presence check, same
    minimum-body floor, same hard body guardrails (clearance/citizenship
    exclusions) the ATS sweep and `ingest_posting` enforce.

    A DICE JOB IS HYDRATED FIRST. Dice's `summary` is a ~500-character preview
    cut mid-word, not the posting body, so a clearance requirement stated
    below that truncation is invisible to the guardrails and the job would
    save looking filtered. `dice.com` is fetchable (unlike `indeed.com`), so
    this fetches `detailsPageUrl` through the same path `ingest_posting` uses
    and filters the real body. If that fetch fails, the preview is used --
    and the response SAYS so on that job's line, because a posting filtered
    on a preview has only been filtered that far.

    WHAT THIS REFUSES, AND WHY IT MATTERS FOR INDEED: a stub with no usable
    body is refused, not saved. Indeed's response has no description field of
    any kind, so an Indeed job's body is always empty -- and the body
    guardrails on empty text return no blockers, which looks exactly like
    passing. Treating that as clean would let this source bypass the
    exclusions entirely, so anything under
    `settings.discover_min_extracted_text_chars` is refused with the reason
    stated. In practice that means **every Indeed result is refused**: use
    Indeed for what it is good for -- finding out which companies are hiring
    and for what -- then `company_add(company)` so the ATS sweep covers them,
    or `ingest_posting(url)` on the employer's own posting URL.

    `source`: "indeed" or "dice". Returns one line per job (ingested, refused,
    or skipped), in the order given.
    """
    user_id = LOCAL_USER_ID

    normalized_source = (source or "").strip().lower()
    normalizer = _TIER_B_NORMALIZERS.get(normalized_source)
    if normalizer is None:
        return f"Unknown source {source!r} -- use 'indeed' or 'dice'."

    payloads, error = _tier_b_payloads(normalized_source, jobs)
    if error:
        return error
    if not payloads:
        return "No jobs given."

    sighting_source = f"session_ingest_{normalized_source}"
    lines = []
    for index, job in enumerate(payloads):
        if not isinstance(job, dict):
            lines.append(f"[{index}] skipped: not a job object")
            continue
        stub = normalizer(job)
        fetch_note: Optional[str] = None
        if normalized_source == "dice" and stub.get("title") and stub.get("company"):
            # Dice's `summary` is a truncated preview: filtering it would be
            # filtering the first paragraph. Hydrate the real body before any
            # guardrail reads it, and keep whatever reason it could not be
            # hydrated so the line below can say so. Skipped for a payload
            # with no title or company, which is refused below either way --
            # no point spending a fetch on it.
            stub, fetch_note = hydrate_stub_body(stub)
        line = _finalize_ingested_stub(
            user_id,
            stub,
            sighting_source=sighting_source,
            body_was_fetched=(normalized_source == "dice" and fetch_note is None),
            fetch_note=fetch_note,
        )
        # Only on a job that actually saved. A refusal already says what
        # stopped it (the no-body refusal carries `fetch_note` itself), and a
        # guardrail refusal needs no footnote about text it never reached.
        if fetch_note and line.startswith("ingested ["):
            line += (
                "\n    NOTE: filtered on Dice's truncated preview only, not the posting body -- "
                f"{fetch_note}. An exclusion stated further down the real posting was not checked."
            )
        lines.append(line)
    return "\n".join(lines)


_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")


def _html_to_text(html: str, max_chars: int = 4000) -> str:
    text = _SCRIPT_STYLE_RE.sub(" ", html)
    text = _TAG_RE.sub(" ", text)
    text = unescape(text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:max_chars]


# How close a stored evidence question has to be to the one being asked to
# count as an answer to it. Questions are matched on normalized text first
# (case, whitespace and trailing punctuation are not the question); this ratio
# catches the rephrasings of one question a session actually produces across
# sessions, and every hit prints the STORED question verbatim, so a loose
# match is visible rather than passed off as the question that was asked.
_EVIDENCE_QUESTION_MATCH_RATIO = 0.8


def _normalize_question(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).strip(" ?.!")


def _stored_evidence_for_question(company_name: str, question: str) -> list[dict[str, Any]]:
    """Already-recorded `company_evidence` rows that answer `question` for this company.

    `list_company_evidence` keeps rows forever and marks anything past 180 days
    `stale` rather than hiding it -- that flag is the whole point of reading
    this back: the session decides whether a two-year-old answer still counts,
    which is not a decision this server can make for it.
    """
    name = (company_name or "").strip()
    asked = _normalize_question(question)
    if not name or not asked:
        return []
    company_row = get_company(name)
    if not company_row:
        return []
    hits: list[dict[str, Any]] = []
    for row in list_company_evidence(company_row["id"]):
        stored = _normalize_question(row.get("question"))
        if not stored:
            continue
        if stored == asked or difflib.SequenceMatcher(None, stored, asked).ratio() >= _EVIDENCE_QUESTION_MATCH_RATIO:
            hits.append(row)
    return hits


def _render_stored_evidence(company_name: str, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"ALREADY RECORDED for {company_name} ({len(rows)} row(s)) -- read this before researching again. "
        "A [STALE] row is older than 180 days: it is not hidden and it is not retracted, you decide "
        "whether it still answers the question."
    ]
    for row in rows:
        stale_note = " [STALE]" if row.get("stale") else ""
        lines.append(
            f"  [{row.get('kind') or 'unknown'}]{stale_note} {row.get('question')}: {row.get('answer')}\n"
            f"      source: {row.get('source_url')} | quote: {row.get('quote') or '(none)'} | "
            f"confidence: {row.get('confidence')} | captured: {row.get('captured_at')}"
        )
    return "\n".join(lines)


@mcp.tool()
def web_research(question: str, budget: int = 5, urls: Optional[list[str]] = None, company: str = "") -> str:
    """Answer a company question with citations -- but YOU find the pages, this server only fetches them.

    THE DIVISION OF LABOUR (read this before calling): this server has no
    web search of its own and never will (Claude Code does not expose one to
    an MCP server it hosts). Call this WITHOUT `urls` first, on a genuine
    research question ("do they let you use Claude Code in interviews",
    "do they port I-140 priority dates") that the posting itself cannot
    answer -- it will tell you to go search with your own tools. Once you
    have found up to `budget` candidate pages, call this AGAIN with the same
    `question` and those `urls`: this fetches each one (public GET only,
    respecting robots.txt) and renders the `company.evidence` question for
    YOU to answer, with a source URL and quote per claim -- never invent a
    fact about a company that is not attributable to a fetched page.

    This is the prepare half of company research -- there
    is no separate `company_research_prepare`; this call already does everything
    "prepare" would (renders `company.evidence` from fetched pages). Once you
    answer the JSON shape this returns, call `company_research_record(
    company=<the COMPANY: name in the prompt below, or your own name for it>,
    token=<prepare_token above>, completion=<your JSON answer>)` to persist
    the answers as `company_evidence` -- read that tool's docstring before
    answering, since it refuses any answer with no `source_url` or no
    `quote` rather than storing an uncited claim.

    WHAT YOU ALREADY KNOW COMES FIRST. Any `company_evidence`
    `company_research_record` has already stored for this company and question
    is printed at the top of EVERY response here, each row carrying its
    `[STALE]` marker (`list_company_evidence` flags anything past 180 days).
    Nothing is suppressed and nothing is decided for you: a recorded answer
    does not stop this preparing a fresh prompt from pages you supply, and a
    stale one is shown rather than ignored -- whether it still holds is your
    call, and re-asking is cheap if it does not.

    `company` names which company to look that up under (the same name you
    would pass to `company_research_record`). Without it, the name is guessed
    from the first URL's host, which only works once you are already passing
    `urls` -- so pass `company` on the first call if you want the lookup to
    happen before you go searching.
    """

    budget = max(1, min(int(budget or 5), 10))

    company_guess = (company or "").strip()
    if not company_guess and urls:
        try:
            host = urlparse(urls[0]).netloc.lower()
            parts = [part for part in host.split(".") if part not in ("www",)]
            if len(parts) >= 2:
                company_guess = parts[-2]
        except Exception:
            company_guess = ""

    stored = _stored_evidence_for_question(company_guess, question)
    stored_block = f"{_render_stored_evidence(company_guess, stored)}\n\n" if stored else ""

    if not urls:
        return stored_block + (
            "This server has no web search of its own -- Tier C research is session-driven by design "
            ": the server fetches and reads pages, it "
            f"does not find them. Search the web yourself for up to {budget} pages that plausibly answer: "
            f"{question!r}. Then call web_research again with the same question, budget, and "
            "urls=[the pages you found]."
            + (
                " (If the rows above already answer it, you can stop here instead -- that is your call, "
                "not this server's.)"
                if stored
                else ""
            )
        )

    pages_blocks: list[str] = []
    failures: list[str] = []
    for url in urls[:budget]:
        try:
            html = fetch_posting_html(url)
        except PostingFetchBlocked as exc:
            failures.append(f"URL: {url}\n(fetch refused: {exc})")
            continue
        except requests.RequestException as exc:
            failures.append(f"URL: {url}\n(fetch failed: {exc})")
            continue
        pages_blocks.append(f"URL: {url}\n{_html_to_text(html)}")
    if not pages_blocks:
        return stored_block + "No page could be fetched, so there is nothing to research:\n\n" + "\n\n".join(failures)
    pages_blocks += failures

    pages_text, _, has_more = paginate_text_blocks(pages_blocks, max_tokens=TOKEN_CAP - 3000)
    prepared = prepare_task(
        "company.evidence",
        company=company_guess or "(unspecified -- infer from the pages)",
        questions=question,
        pages=pages_text,
    )
    rendered = common._capped_prepared_response(
        prepared, len(urls[:budget]), "Fetch fewer pages at once, or retry with"
    )
    if rendered.startswith("Refusing to return this:"):
        return rendered
    note = "\n\n(some fetched pages were dropped to stay under the token cap)" if has_more else ""
    # The stored rows go in front of the prompt, not instead of it: a fresh
    # prompt is still prepared, because deciding that a recorded answer
    # settles the question is the session's job.
    return stored_block + rendered + note


# ---------------------------------------------------------------------------
# company_research_record -- the write half of the company_research
# pair. `web_research` above already IS company_research_prepare (see its
# own docstring): it renders `company.evidence` from fetched pages and hands
# back a `prepare_token`. Nothing previously closed the loop -- `record_company_
# evidence` (job_search_mcp/storage/user_store.py) existed, tested, and had
# exactly zero callers. This is the caller.
#
# What it writes is now also READ: `web_research` surfaces the stored rows for
# the company and question, staleness marker included, before preparing a
# fresh prompt -- so asking the same question twice is not a second round of
# fetching and answering from scratch.
# ---------------------------------------------------------------------------

_EVIDENCE_KINDS = ("stated", "inferred", "not_found")
# Validation source for the `kind` a company.evidence completion reports per
# rule 3 ("distinguish what the company states from what you infer").
# `company_evidence.kind` is its own column (see the CREATE TABLE in
# user_store.py) -- `record_company_evidence` takes and validates it directly,
# so no folding/unfolding happens here.


@mcp.tool()
def company_research_record(company: str, token: str, completion: str) -> str:
    """Persist YOUR answer to a `web_research` (company.evidence) prompt as citeable company_evidence.

    The write half of the tool pair the plan calls `company_research_prepare`/
    `company_research_record` -- `web_research` (above) is the prepare half;
    there is no separate `company_research_prepare` tool because `web_research`
    already does exactly that. `company` names which tracked company this
    evidence is filed under -- read it off the `COMPANY:` line in the prompt
    `web_research` handed you (or supply your own best name for it); a
    company not seen before is added the same way `company_add` does.

    Honours `company.evidence.md` rule 2 exactly: an answer without a quote
    is not an answer. Every answer in the completion must carry a non-empty
    `source_url` AND a non-empty `quote` -- an answer missing either is
    refused, and REFUSING REJECTS THE WHOLE COMPLETION (nothing from it is
    saved), the same all-or-nothing discipline `triage_record` uses for a
    verdict with no supporting quote. This is deliberately strict even for a
    `"not_found"` finding: rule 4 allows reports of absence, but rule 5 --
    never invent a fact about a company -- means even "the pages don't
    mention it" must be pinned to the specific page that was checked, not
    asserted free-floating.
    """

    company_name = (company or "").strip()
    if not company_name:
        return "company_research_record needs a company name (see the COMPANY: line web_research rendered)."

    try:
        payload = accept_completion(token, completion)
    except CompletionInvalid as exc:
        return f"Not recorded: {exc}"

    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, list) or not answers:
        return "Not recorded: company.evidence completion has no answers."

    parsed: list[dict[str, Any]] = []
    for entry in answers:
        if not isinstance(entry, dict):
            return "Not recorded: a company.evidence answer is not an object."
        question = str(entry.get("question") or "").strip()
        answer_text = str(entry.get("answer") or "").strip()
        kind = str(entry.get("kind") or "").strip().lower()
        source_url = str(entry.get("source_url") or "").strip()
        quote = str(entry.get("quote") or "").strip()
        if kind not in _EVIDENCE_KINDS:
            return (
                f"Not recorded: answer for {question!r} has kind {entry.get('kind')!r}, expected one of "
                f"{_EVIDENCE_KINDS}."
            )
        if not source_url or not quote:
            return (
                f"Not recorded: answer for {question!r} has no {'source_url' if not source_url else 'quote'} -- "
                "an answer without a quote is not an answer (company.evidence rule 2). Nothing from this "
                "completion was saved; re-answer with a citation or drop the question."
            )
        try:
            confidence = max(0.0, min(1.0, float(entry.get("confidence", 0.0) or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        parsed.append(
            {
                "question": question,
                "answer": answer_text,
                "kind": kind,
                "source_url": source_url,
                "quote": quote,
                "confidence": confidence,
            }
        )

    company_row = upsert_company(company_name, added_by="session")
    company_id = company_row["id"]

    lines = [f"{len(parsed)} answer(s) recorded as company_evidence for {company_row.get('name')}:"]
    for item in parsed:
        record_company_evidence(
            company_id,
            item["question"],
            item["answer"],
            item["source_url"],
            kind=item["kind"],
            quote=item["quote"],
            confidence=item["confidence"],
        )
        lines.append(f"  [{item['kind']}] {item['question']}: {item['answer']} (source: {item['source_url']})")
    return "\n".join(lines)


@mcp.tool()
def company_evidence_get(company: str) -> str:
    """Read back recorded `company_evidence` for one company, staleness marker included.

    `list_company_evidence` (user_store.py) already flags any row older than
    180 days as `stale` rather than dropping it -- this surfaces that flag
    explicitly on every line instead of hiding it, so a stale answer is read
    as "discount this, it may be out of date" rather than presented with the
    same confidence as a fresh one. See `company.evidence.md` rule 5 (note
    when a source is old).
    """

    company_row = get_company((company or "").strip())
    if not company_row:
        return f"No tracked company named {company!r} -- call company_add or company_research_record first."

    rows = list_company_evidence(company_row["id"])
    if not rows:
        return f"No company_evidence recorded yet for {company_row.get('name')}."

    lines = [f"{len(rows)} evidence row(s) for {company_row.get('name')}:"]
    for row in rows:
        kind = row.get("kind") or "unknown"
        answer_text = row.get("answer") or ""
        stale_note = " [STALE]" if row.get("stale") else ""
        lines.append(
            f"  [{kind}]{stale_note} {row.get('question')}: {answer_text}\n"
            f"      source: {row.get('source_url')} | quote: {row.get('quote') or '(none)'} | "
            f"confidence: {row.get('confidence')} | captured: {row.get('captured_at')}"
        )
    return "\n".join(lines)
