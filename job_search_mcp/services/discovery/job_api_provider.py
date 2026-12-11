"""Tier B normalizer, and the fetch side of Tier C posting ingest.

Two distinct jobs share this module because they both end at the same place:
a stub dict shaped exactly like `ats_provider.normalize_stub` produces, so that
`ats_provider.passes_title_gate`, `blocking_body_matches` and `prefilter_stub`
-- the guardrails -- run on it identically, regardless of which tier the
posting came from.

1. **Tier B (first-party job APIs).** Indeed and Dice are connected to this
   workstation as MCP servers and are consumed BY THE SESSION, not by this
   server -- the session calls `search_jobs` on those MCPs directly, under the
   session's own model and subscription, and the raw results never touch this
   backend as a search call. What lands here is the *payload*: the session
   hands one job's payload from either MCP to the caller, and
   `normalize_indeed_job` / `normalize_dice_job` reshape it into the common
   stub. Both MCPs were called live on 2026-09-08 and the mappings below are
   written against what they actually returned -- see each function's
   docstring for the observed keys. The two shapes are not alike:

   * **Dice** returns JSON: `{"data": [...jobs...], "metadata": {...}}`, one
     job being a flat dict with `detailsPageUrl`, `id`/`guid`,
     `workplaceTypes`/`isRemote`, `companyName`, `postedDate`,
     `willingToSponsor`, and a `summary` that is a ~500-character truncated
     preview rather than the posting body. Because the guardrails can only
     match text they are given, `hydrate_stub_body` replaces that preview
     with the real body (fetched from `detailsPageUrl` through the same path
     as item 2 below) before the guardrails run.
   * **Indeed** returns a single markdown string of `**Label:** value` lines
     per job (`parse_indeed_markdown` turns it into dicts). It has **no body
     field of any kind**, and its `Job Id` is a per-response index
     (`JOBSEARCH_11`), not a stable posting id. A bodyless stub cannot be
     filtered by the body guardrails -- `blocking_body_matches` finds no
     blockers because there is no text, which looks identical to passing --
     so `mcp_discovery.ingest_jobs` refuses to save any stub whose body is
     under `settings.discover_min_extracted_text_chars`.

2. **Tier C ingest (`ingest_posting`).** The session searches the open web with
   its own tools and hands this server a URL. This module fetches it --
   respecting robots.txt, refusing any host this project has decided is
   login-gated or out of scope -- parses it with the existing
   `posting_extractor`, and normalizes the result into the same stub shape.

No credentialed scraping happens anywhere in this file. No login flow, no
reverse-engineered endpoint, no CAPTCHA handling. If a posting can only be
reached by signing in, `ingest_posting` refuses it.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any, Callable, Optional
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import requests

from ...utils.logger import logger
from .posting_extractor import ExtractedPosting, extract_posting_from_html

_USER_AGENT = "JobSearchMCP-PostingIngest/0.1"

# Sites this project has decided never to fetch for postings: LinkedIn and
# Glassdoor gate job detail behind a login wall for anything beyond the teaser,
# and Indeed is already covered as a Tier B *API* (consumed by the session, see
# module docstring) -- scraping its HTML in addition would be the exact
# "credentialed scraping" / "JobSpy-class scraper" pattern
# this server rules out. This is a hard refusal, not
# a robots.txt check, because relying on robots.txt alone would let a future
# change to one of these sites' robots.txt silently re-open scraping we
# deliberately don't want.
_OUT_OF_SCOPE_DOMAINS = {"linkedin.com", "glassdoor.com", "indeed.com"}

_robots_cache: dict[str, robotparser.RobotFileParser] = {}


class PostingFetchBlocked(RuntimeError):
    """Raised when a fetch is refused: robots.txt disallow, or an out-of-scope host."""


_MAX_REDIRECTS = 5


def require_public_url(url: str) -> None:
    """Refuse anything but http(s) to a host whose every address is publicly routable.

    URLs reach this server from web content, so a link to localhost or a cloud
    metadata address must not be fetched. A host that re-resolves differently
    between this check and the connection (DNS rebinding) is not covered.
    """
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        raise PostingFetchBlocked("that link is not a valid URL") from None
    if parsed.scheme not in ("http", "https"):
        raise PostingFetchBlocked(f"only http and https links can be fetched, not {parsed.scheme or 'this'}")
    host = parsed.hostname
    if not host:
        raise PostingFetchBlocked("that link has no host")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, port)}
    except (OSError, UnicodeError):
        raise PostingFetchBlocked(f"could not resolve {host}") from None
    for address in addresses:
        try:
            public = ipaddress.ip_address(address.split("%")[0]).is_global
        except ValueError:
            public = False
        if not public:
            raise PostingFetchBlocked(f"{host} is not a public address, so it will not be fetched")


def get_public(
    url: str,
    *,
    headers: dict[str, str],
    timeout: int,
    check: Optional[Callable[[str], None]] = None,
) -> requests.Response:
    """GET `url`, following up to 5 redirects by hand so every hop is checked before it is requested."""
    for _ in range(_MAX_REDIRECTS + 1):
        require_public_url(url)
        if check:
            check(url)
        response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=False)
        location = response.headers.get("Location")
        if response.is_redirect and location:
            url = urljoin(url, location)
            continue
        return response
    raise PostingFetchBlocked("too many redirects")


def _domain(url: str) -> str:
    return urlparse(url).netloc.lower()


def _is_out_of_scope(domain: str) -> bool:
    return any(domain == blocked or domain.endswith(f".{blocked}") for blocked in _OUT_OF_SCOPE_DOMAINS)


def is_out_of_scope_url(url: str) -> bool:
    """True when `url`'s host is one `ingest_posting` refuses outright.

    Public because a Tier B caller needs it to give honest advice: an Indeed
    result's only link is a `to.indeed.com` redirect, and `indeed.com` is out
    of scope, so telling the session "call `ingest_posting` on it" would send
    it into a guaranteed refusal. See `mcp_discovery.ingest_jobs`.
    """
    return bool(url) and _is_out_of_scope(_domain(url))


def _robots_parser(url: str) -> robotparser.RobotFileParser:
    origin = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    parser = _robots_cache.get(origin)
    if parser is None:
        parser = robotparser.RobotFileParser()
        parser.set_url(f"{origin}/robots.txt")
        try:
            parser.read()
        except Exception:
            # Unreachable robots.txt: urllib's own convention on a fetch error
            # is to leave the parser with no rules loaded, which `can_fetch`
            # treats as allow-all. Made explicit here rather than relying on
            # that being the observed behaviour on every Python version.
            parser.parse([])
        _robots_cache[origin] = parser
    return parser


def _check_fetch_allowed(url: str) -> None:
    domain = _domain(url)
    if _is_out_of_scope(domain):
        raise PostingFetchBlocked(f"{domain} is out of scope for ingest (see module docstring)")
    parser = _robots_parser(url)
    if not parser.can_fetch(_USER_AGENT, url):
        raise PostingFetchBlocked(f"robots.txt disallows fetching {url}")


def fetch_posting_html(url: str, *, timeout: int = 20) -> str:
    """Fetch one posting page. Public GET only -- no auth header, ever.

    Raises `PostingFetchBlocked` before making any request if the host is out
    of scope or robots.txt disallows the path. This is the only place in the
    ingest path that touches the network.
    """
    response = get_public(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        timeout=timeout,
        check=_check_fetch_allowed,
    )
    response.raise_for_status()
    return response.text


def _stub_from_extracted(posting: ExtractedPosting) -> dict[str, Any]:
    """`ExtractedPosting` reshaped into the `normalize_stub` field set.

    Field-for-field mapping so the guardrails (`passes_title_gate`,
    `blocking_body_matches`, `prefilter_stub`) -- all written against
    `normalize_stub`'s keys -- work on this unchanged.
    """
    locations = [posting.location] if posting.location else []
    return {
        "title": posting.job_title,
        "url": posting.canonical_url,
        "company": posting.company,
        "location": posting.location or "",
        "locations": locations,
        "declared_remote_mode": posting.remote_mode if posting.remote_mode != "unknown" else "",
        "compensation": None,
        "source_domain": posting.source_domain,
        "source_quality": posting.source_quality,
        "posted_at": posting.posted_at,
        "employment_type": posting.employment_type,
        "apply_url": posting.apply_url or posting.canonical_url,
        "description_html": None,
        "description_text": posting.raw_text or None,
        "provider": "ingest",
        "sponsorship_policy": "unknown",
        # schema.org `JobPosting.identifier`, when the page's JSON-LD carries
        # one -- see `posting_extractor._extract_identifier`, which reads
        # both shapes the field legitimately takes (bare string and
        # `PropertyValue`). `None` when the page has no JSON-LD JobPosting
        # node, or that node has no `identifier`. Never derived from `url`,
        # for the same reason `ats_provider._extract_req_id` never is.
        "req_id": posting.identifier,
    }


def ingest_posting(url: str, *, user_id: Optional[int] = None) -> dict[str, Any]:
    """Fetch, parse and normalize a session-supplied posting URL.

    This is the server half of the Tier C division of labour: the session searched and found the
    URL, this function does what `ATSAPIProvider` does for a catalog posting --
    fetch, parse, normalize into the same stub shape -- so the identical
    guardrails apply regardless of which tier a posting came from.

    `user_id` is accepted so a caller can attribute the ingest, but nothing is
    persisted here -- exactly like `ats_provider`, this module only produces
    stubs. Writing into `discovered_roles` (via the same path the ATS sweep
    uses) is the caller's job, e.g. the `ingest_posting` MCP tool.
    """
    html = fetch_posting_html(url)
    posting = extract_posting_from_html(url, html)
    stub = _stub_from_extracted(posting)
    logger.info("Ingested posting", url=posting.canonical_url, company=posting.company, title=posting.job_title)
    return stub


def hydrate_stub_body(stub: dict[str, Any]) -> tuple[dict[str, Any], Optional[str]]:
    """Replace a stub's preview body with the real posting body, fetched from its own URL.

    Exists for Dice, whose `summary` is a ~500-character preview cut mid-word
    (see `normalize_dice_job`). The guardrails -- `blocking_body_matches` and
    the minimum-body floor -- can only ever match what they are given, so a
    clearance requirement stated below that truncation is invisible and the
    posting saves looking filtered. This runs the SAME fetch+parse path
    `ingest_posting` uses (`fetch_posting_html` + `extract_posting_from_html`,
    robots.txt and the out-of-scope list included) so the guardrails see the
    whole posting instead of its first paragraph.

    Returns `(stub, note)`. `note` is `None` when the body was genuinely
    replaced; otherwise it is a short reason the preview is still in place, for
    the caller to SAY rather than degrade silently -- a stub still carrying a
    preview has been filtered on a preview, and that is a fact about how much
    the refusal-or-save means.

    Only `description_text` is taken from the fetched page. Every other field
    stays as the provider stated it: Dice's own `postedDate`, `employmentType`
    and `willingToSponsor` are structured data, better than anything parsed
    back out of the rendered page.
    """
    url = str(stub.get("url") or "").strip()
    if not url:
        return stub, "the payload carries no posting URL, so the preview body is all there is"
    if is_out_of_scope_url(url):
        return stub, f"{_domain(url)} is out of scope for fetching, so only the provider's preview was filtered"
    try:
        html = fetch_posting_html(url)
        posting = extract_posting_from_html(url, html)
    except PostingFetchBlocked as exc:
        return stub, f"fetch refused ({exc}), so only the provider's preview was filtered"
    except Exception as exc:
        return stub, f"fetch failed ({type(exc).__name__}: {exc}), so only the provider's preview was filtered"

    body = (posting.raw_text or "").strip()
    preview = str(stub.get("description_text") or "").strip()
    if len(body) <= len(preview):
        return stub, (
            f"the fetched page parsed to {len(body)} chars, no more than the provider's "
            f"{len(preview)}-char preview, so only the preview was filtered"
        )
    logger.info("Hydrated posting body", url=url, preview_chars=len(preview), body_chars=len(body))
    return {**stub, "description_text": body}, None


def _first_present(job: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = job.get(key)
        if value not in (None, ""):
            return value
    return None


# One `**Label:** value` line of an Indeed MCP response. Verified against a
# live `search_jobs` call on 2026-09-08: the response is a single markdown
# string, not JSON, and every field a job carries arrives on its own line in
# exactly this form.
_INDEED_FIELD_RE = re.compile(r"^\s*\*\*(?P<label>[^*:]+):\*\*\s*(?P<value>.*?)\s*$")


def _indeed_label_key(label: str) -> str:
    return label.strip().lower().replace(" ", "_")


def parse_indeed_markdown(response: str) -> list[dict[str, Any]]:
    """Split an Indeed MCP `search_jobs` response into one dict per job.

    VERIFIED (live `search_jobs` call, 2026-09-08): the Indeed MCP does NOT
    return JSON. It returns one markdown string containing a run of
    `**Label:** value` lines per job, jobs separated by a blank line:

        **Job Title:** Senior Backend Engineer
        **Job Id:** JOBSEARCH_11
        **Company:** Example Co
        **Location:** Austin, TX
        **Posted on:** ...
        **Job Type:** Full-time
        **Compensation:** ...
        **View Job URL:** https://to.indeed.com/aa6699fd2bdk

    Labels are lowercased and underscored into keys (`job_title`, `job_id`,
    `company`, `location`, `posted_on`, `job_type`, `compensation`,
    `view_job_url`), so `normalize_indeed_job` reads them by name and any
    label Indeed adds later still arrives in the dict instead of being
    dropped. A `Job Title` line starts a new record, so a job that is missing
    some of the other labels does not absorb the next job's fields.

    Note what is NOT in that list: there is no description, body, or snippet
    field. An Indeed job parsed here therefore has no text for the body
    guardrails to read -- see `normalize_indeed_job`, and the no-body refusal
    in `mcp_discovery.ingest_jobs` that stops such a stub being saved.
    """
    records: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for line in (response or "").splitlines():
        match = _INDEED_FIELD_RE.match(line)
        if not match:
            continue
        key = _indeed_label_key(match.group("label"))
        if key == "job_title" and current:
            records.append(current)
            current = {}
        current[key] = match.group("value").strip()
    if current:
        records.append(current)
    return [record for record in records if record.get("job_title")]


def normalize_indeed_job(job: dict[str, Any]) -> dict[str, Any]:
    """One parsed Indeed job (see `parse_indeed_markdown`), normalized to the common stub shape.

    VERIFIED (live `search_jobs` call, 2026-09-08). Two facts about the real
    response shape the field mapping below is built around:

    1. **There is no body.** The response carries `Job Title`, `Job Id`,
       `Company`, `Location`, `Posted on`, `Job Type`, `Compensation` and
       `View Job URL` -- and nothing else. No description, no snippet, no
       teaser. `description_text` is therefore always `None` here, which
       means `ats_provider.blocking_body_matches` has nothing to match and
       returns no blockers: on a bodyless stub the clearance and citizenship
       exclusions do not pass, they simply never run. That is why
       `mcp_discovery.ingest_jobs` refuses to save a stub whose body is
       under `settings.discover_min_extracted_text_chars` instead of treating
       "no blockers" as "clean" -- an Indeed hit is a lead (which company is
       hiring, and for what), not a posting.

    2. **`Job Id` is positional, not stable.** It arrives as `JOBSEARCH_11`:
       an index into that one response's result list, which refers to a
       different job in the next search. It is deliberately NOT mapped to
       `req_id`. `freshness.py` keys `repost_count` and body-drift off
       `role_sightings.req_id`, so feeding it a per-response index would
       manufacture false reposts across unrelated postings -- the same
       failure mode `ats_provider._extract_req_id` refuses URL-derived ids to
       avoid. Indeed exposes no stable posting id in this response, so
       `req_id` is always `None` here. That is the honest answer, and it is
       an assertion in `tests/test_job_api_provider.py`, not just a comment.

    `View Job URL` is a `to.indeed.com` redirect. It is kept as `url` /
    `apply_url` because it is the only link the response gives, but note that
    `indeed.com` is in `_OUT_OF_SCOPE_DOMAINS`, so `ingest_posting` cannot
    hydrate it -- the way to turn an Indeed lead into a real posting is the
    employer's own careers page (`company_add`), not this URL.
    """
    title = str(_first_present(job, "job_title", "title", "jobTitle") or "").strip()
    company = str(_first_present(job, "company", "companyName", "company_name") or "").strip()
    url = str(_first_present(job, "view_job_url", "url", "link") or "").strip()
    location = str(_first_present(job, "location", "formattedLocation") or "").strip()
    posted_at = _first_present(job, "posted_on", "postedAt", "posted_at")
    employment_type = str(_first_present(job, "job_type", "jobType", "employmentType") or "unknown").strip() or "unknown"
    domain = urlparse(url).netloc.lower() if url else "indeed.com"
    return {
        "title": title,
        "url": url,
        "company": company,
        "location": location,
        "locations": [location] if location else [],
        "declared_remote_mode": "remote" if "remote" in location.lower() else "",
        "compensation": _first_present(job, "compensation", "salary"),
        "source_domain": domain,
        "source_quality": "aggregator",
        # Indeed states this as free text ("Posted on: ..."), which is not
        # necessarily an ISO timestamp -- carried through verbatim rather than
        # reformatted into something that looks more precise than it is.
        "posted_at": str(posted_at) if posted_at else None,
        "employment_type": employment_type,
        "apply_url": url or None,
        "description_html": None,
        # Always None: the response has no body field at all (see docstring).
        "description_text": None,
        "provider": "indeed",
        "sponsorship_policy": "unknown",
        # Always None: `Job Id` is `JOBSEARCH_nn`, a per-response index, and
        # nothing in the response is a stable posting id (see docstring).
        "req_id": None,
    }


# Dice's `workplaceTypes` entries, as observed live, mapped onto this
# codebase's remote-mode vocabulary ("remote"/"hybrid"/"onsite", or "" for
# "the provider did not say") -- the same three values
# `ats_provider._PROVIDER_REMOTE_MODES` and `posting_extractor._infer_remote_mode`
# produce, so `declared_remote_mode` means the same thing on every tier.
_DICE_WORKPLACE_TYPES = {
    "remote": "remote",
    "hybrid": "hybrid",
    "on-site": "onsite",
    "onsite": "onsite",
    "on site": "onsite",
    "in person": "onsite",
}


def _dice_remote_mode(job: dict[str, Any]) -> str:
    """Dice's `workplaceTypes` list, falling back to its `isRemote` boolean.

    A posting that declares several workplace types has not declared one mode,
    so this returns "" (unknown) rather than picking the first -- the stub
    should say "Dice didn't tell us" instead of asserting something the
    payload does not.
    """
    raw = job.get("workplaceTypes")
    if isinstance(raw, str):
        raw = [raw]
    modes = set()
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            mapped = _DICE_WORKPLACE_TYPES.get(str(entry).strip().lower())
            if mapped:
                modes.add(mapped)
    if len(modes) == 1:
        return modes.pop()
    if modes:
        return ""
    # No usable workplaceTypes: `isRemote` True is an unambiguous statement,
    # while False only rules remote out -- it does not distinguish hybrid from
    # onsite, so it yields "" rather than a guess.
    return "remote" if job.get("isRemote") is True else ""


def normalize_dice_job(job: dict[str, Any]) -> dict[str, Any]:
    """One Dice MCP `search_jobs` result, normalized to the common stub shape.

    VERIFIED (live `search_jobs` call, 2026-09-08): Dice returns JSON --
    `{"data": [ ...jobs... ], "metadata": {...}}` -- and one element of `data`
    is what this function takes. The keys observed on a real job object, and
    where each one goes:

    * `detailsPageUrl` -> `url` / `apply_url`. This is the posting link; there
      is no `url`, `link`, `detailUrl` or `jobUrl` key. Getting this wrong
      cost both the apply link and the canonical URL that dedupe keys on.
    * `id` (32-hex) -> `req_id`, and `guid` as the fallback. A payload field,
      never parsed out of the URL, for the reason
      `ats_provider._extract_req_id` gives.
    * `workplaceTypes` (a list, e.g. `["Remote"]`) and `isRemote` (a boolean)
      -> `declared_remote_mode`, via `_dice_remote_mode`. There is no
      singular `workplaceType` key.
    * `jobLocation` -> `location`, but it was `null` on live results even for
      postings with a stated location, so `location` is frequently "". No
      location is invented from the workplace type: a remote posting gets
      `declared_remote_mode == "remote"` and an empty `location`.
    * `companyName` -> `company`, `title` -> `title`, `postedDate` (ISO 8601,
      e.g. "2026-09-02T17:59:41Z") -> `posted_at`, `employmentType`
      (e.g. "Contract") -> `employment_type`, `salary` (free text, e.g.
      "Depends on Experience") -> `compensation`.
    * `willingToSponsor` (boolean) -> `sponsorship_policy`, kept because
      Dice's own filter for it is a first-class structured signal.

    `summary` -> `description_text`, with one important caveat: **it is a
    truncated preview**, about 500 characters and cut mid-word, not the
    posting body. It is long enough to clear
    `settings.discover_min_extracted_text_chars` (350), so guardrails run on
    it and report nothing while an exclusion stated further down the real
    posting goes unseen. That is why this function is not the end of the Dice
    path: `mcp_discovery.ingest_jobs` calls `hydrate_stub_body` on the stub
    this returns, which fetches `detailsPageUrl` (dice.com, unlike
    indeed.com, is not out of scope) and swaps the preview for the real body
    BEFORE any guardrail reads it, falling back to the preview -- and saying
    so -- only when that fetch fails.

    Observed keys deliberately dropped: `employerType` ("Recruiter"),
    `easyApply`, `clientBrandId`, `companyPageUrl`, `modifiedDate`, `score`,
    `workFromHomeAvailability`. The stub field set is fixed -- it is the
    contract `ats_provider.normalize_stub` defines and the guardrails are
    written against -- so adding keys here would either break that contract
    or need a schema change across all three tiers.
    """
    title = str(_first_present(job, "title", "jobTitle", "positionTitle") or "").strip()
    company = str(_first_present(job, "company", "companyName", "employerName") or "").strip()
    url = str(_first_present(job, "detailsPageUrl", "url", "link", "jobUrl") or "").strip()
    raw_location = _first_present(job, "jobLocation", "location")
    location = str(raw_location).strip() if isinstance(raw_location, str) else ""
    summary = str(_first_present(job, "summary", "description", "jobDescription") or "").strip()
    posted_at = _first_present(job, "postedDate", "posted_date", "datePosted")
    employment_type = str(_first_present(job, "employmentType", "employment_type") or "unknown").strip() or "unknown"
    remote_mode = _dice_remote_mode(job)
    sponsors = job.get("willingToSponsor")
    if sponsors is None:
        sponsors = job.get("willing_to_sponsor")
    sponsorship_policy = "yes" if sponsors is True else "no" if sponsors is False else "unknown"
    domain = urlparse(url).netloc.lower() if url else "dice.com"
    req_id = _first_present(job, "id", "guid", "jobId", "job_id", "positionId")
    return {
        "title": title,
        "url": url,
        "company": company,
        "location": location,
        "locations": [location] if location else [],
        "declared_remote_mode": remote_mode or ("remote" if "remote" in location.lower() else ""),
        "compensation": _first_present(job, "salary", "payRate", "compensation"),
        "source_domain": domain,
        "source_quality": "aggregator",
        "posted_at": str(posted_at) if posted_at else None,
        "employment_type": employment_type,
        "apply_url": url or None,
        "description_html": None,
        # Dice's own truncated preview, not the posting body (see docstring).
        "description_text": summary or None,
        "provider": "dice",
        "sponsorship_policy": sponsorship_policy,
        "req_id": str(req_id) if req_id not in (None, "") else None,
    }
