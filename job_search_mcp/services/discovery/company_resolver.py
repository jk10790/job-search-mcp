"""Resolve companies to public ATS boards, and grow the tracked catalog.

This is the importable service behind the `company_add` MCP tool: given a bare
company name or a careers URL, is there a public ATS board for it? A board that
resolves is recorded in the `companies` table in the data dir, which is merged over
the shipped catalog on every search.

No credentialed scraping happens here. Every probe below is a plain GET against
a documented, public ATS list endpoint -- the same ones `ats_provider.py`
already reads at search time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from ...storage.user_store import upsert_company
from ...utils.logger import logger
from .ats_provider import detect_api
from .source_catalog import TrackedCompany

_USER_AGENT = "JobSearchMCP-CompanyResolver/1.0"

# Provider probes triable from a bare name -- no careers_url needed yet, just a
# guessed board token. These are the providers whose board token is a single
# slug that `candidate_tokens` can plausibly guess from a company name.
#
# Workday is deliberately absent: a Workday board token is a tenant subdomain
# plus a site name (e.g. capitalone.wd12.myworkdayjobs.com/Capital_One), which
# is not guessable from a company name the way "greenhouse.io/<token>" is. A
# Workday board only resolves here once a careers URL is already known --
# `detect_api` reads it via regex, same as the ATS sweep does.
_PROBE_PROVIDERS: tuple[tuple[str, str, str], ...] = (
    (
        "greenhouse",
        "https://boards-api.greenhouse.io/v1/boards/{token}/jobs",
        "https://job-boards.greenhouse.io/{token}",
    ),
    (
        "ashby",
        "https://api.ashbyhq.com/posting-api/job-board/{token}?includeCompensation=true",
        "https://jobs.ashbyhq.com/{token}",
    ),
    (
        "lever",
        "https://api.lever.co/v0/postings/{token}?mode=json",
        "https://jobs.lever.co/{token}",
    ),
    (
        "smartrecruiters",
        "https://api.smartrecruiters.com/v1/companies/{token}/postings",
        "https://jobs.smartrecruiters.com/{token}",
    ),
)


@dataclass(frozen=True)
class ResolutionAttempt:
    """One provider probe, whether it hit or missed.

    Kept even on failure -- this is the whole point. A failed `resolve_company`
    call returns these so the session knows what was already tried and can
    supply a better URL instead of re-guessing the same tokens.
    """

    provider: str
    url: str
    ok: bool
    reason: str = ""
    postings: Optional[int] = None


@dataclass(frozen=True)
class ResolutionResult:
    """Outcome of `resolve_company`.

    `company` is set only when `resolved` is True, and is the row `upsert_company`
    returned -- already persisted. On failure no row is written; `attempts`
    carries everything that was tried instead.
    """

    resolved: bool
    name: str
    attempts: list[ResolutionAttempt] = field(default_factory=list)
    company: Optional[dict[str, Any]] = None

    @property
    def providers_tried(self) -> list[str]:
        return [attempt.provider for attempt in self.attempts]

    @property
    def urls_tried(self) -> list[str]:
        return [attempt.url for attempt in self.attempts]


def candidate_tokens(name: str) -> list[str]:
    """Board tokens a company plausibly uses, most likely first.

    The rule: strip common corporate suffixes, then try the words mashed
    together, hyphenated, and the first word alone. Kept as a free function so
    any caller can inspect what will be tried without making a request.
    """
    cleaned = re.sub(
        r"\b(inc|llc|corp|corporation|ltd|limited|co|company|group|technologies|holdings)\b\.?",
        " ",
        name,
        flags=re.IGNORECASE,
    )
    words = re.findall(r"[A-Za-z0-9]+", cleaned)
    if not words:
        return []
    joined = "".join(words).lower()
    hyphenated = "-".join(word.lower() for word in words)
    return list(dict.fromkeys([joined, hyphenated, words[0].lower()]))


def _looks_like_url(value: str) -> bool:
    return bool(re.match(r"^https?://", value.strip(), re.IGNORECASE))


def _count_postings(payload: Any) -> Optional[int]:
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        for key in ("jobs", "content"):
            if isinstance(payload.get(key), list):
                return len(payload[key])
    return None


def probe_board(provider: str, api_url: str, timeout: int = 15) -> ResolutionAttempt:
    """One GET against a candidate board URL. Never raises.

    Public so other callers that need "does this URL resolve to a live board,
    and how many postings does it carry" -- e.g. verifying a harvested token --
    share this exact rule (an empty board reads the same as a wrong guess) instead of
    reimplementing it.
    """
    try:
        response = requests.get(api_url, headers={"User-Agent": _USER_AGENT}, timeout=timeout)
    except requests.RequestException as exc:
        return ResolutionAttempt(provider=provider, url=api_url, ok=False, reason=str(exc))
    if not response.ok:
        return ResolutionAttempt(provider=provider, url=api_url, ok=False, reason=f"HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError:
        return ResolutionAttempt(provider=provider, url=api_url, ok=False, reason="response was not JSON")
    postings = _count_postings(payload)
    if not postings:
        # An empty board reads the same as a wrong guess -- a hit must actually
        # contain postings, so a 200 with zero postings is a miss.
        return ResolutionAttempt(provider=provider, url=api_url, ok=False, reason="board has no postings", postings=postings)
    return ResolutionAttempt(provider=provider, url=api_url, ok=True, reason=f"{postings} postings", postings=postings)


def _infer_name_from_url(url: str) -> str:
    """A human-readable name derived from a careers URL's board token.

    Ambiguous by construction: a URL carries a board *token* ("Capital_One"),
    not a display name ("Capital One"). This is a best-effort guess, not a
    fact -- good enough to write a row under, and `upsert_company` matches
    case-insensitively so a later correction (e.g. via a `catalog` re-seed)
    updates the same row rather than duplicating it.
    """
    parsed = urlparse(url)
    segments = [part for part in parsed.path.split("/") if part]
    token = segments[-1] if segments else parsed.netloc.split(".")[0]
    name = token.replace("_", " ").replace("-", " ").strip().title()
    return name or url


def resolve_company(
    name_or_url: str,
    *,
    timeout: int = 15,
    added_by: str = "session",
) -> ResolutionResult:
    """Find a public ATS board for a company, and record it if found.

    Two input shapes:

    - A bare name ("Datadog"): candidate board tokens come from
      `candidate_tokens`, and each is probed against
      greenhouse / ashby / lever / smartrecruiters.
    - A URL (a careers page, or an ATS board URL): reuses
      `ats_provider.detect_api` so the exact same regex that governs the ATS
      sweep decides whether this URL is a recognized board -- including
      workday and smartrecruiters, whose token shape a bare name cannot guess.

    On success, writes (or updates) a `companies` row via `upsert_company(...,
    added_by=added_by)` and returns it in `ResolutionResult.company`.

    On failure, writes NO row. `ResolutionResult.attempts` (and the
    `providers_tried` / `urls_tried` conveniences) carry every provider and URL
    that was tried, so the session can hand back a better URL instead of
    re-guessing the same tokens. A resolver that only says "not found" gives
    the session nothing to act on -- that is the acceptance bar this satisfies.
    """
    raw = (name_or_url or "").strip()
    if not raw:
        return ResolutionResult(resolved=False, name=raw, attempts=[])

    attempts: list[ResolutionAttempt] = []

    if _looks_like_url(raw):
        synthetic = TrackedCompany(
            name=raw,
            enabled=True,
            provider="",
            careers_url=raw,
            api_url="",
            tags=[],
            sponsorship_policy="unknown",
        )
        detected = detect_api(synthetic)
        if detected is None:
            # detect_api recognized no provider pattern in this URL at all --
            # nothing to probe, so there is only the URL itself to report back.
            return ResolutionResult(
                resolved=False,
                name=raw,
                attempts=[ResolutionAttempt(provider="unknown", url=raw, ok=False, reason="no recognized ATS URL pattern")],
            )
        attempt = probe_board(detected["type"], detected["url"], timeout)
        attempts.append(attempt)
        if not attempt.ok:
            return ResolutionResult(resolved=False, name=raw, attempts=attempts)
        company_name = _infer_name_from_url(raw)
        row = upsert_company(
            company_name,
            provider=detected["type"],
            careers_url=raw,
            api_url=detected["url"],
            tags=["resolved"],
            sponsorship_policy="unknown",
            added_by=added_by,
        )
        logger.info("Resolved company from URL", name=company_name, provider=detected["type"])
        return ResolutionResult(resolved=True, name=company_name, attempts=attempts, company=row)

    for token in candidate_tokens(raw):
        for provider, api_template, careers_template in _PROBE_PROVIDERS:
            api_url = api_template.format(token=token)
            attempt = probe_board(provider, api_url, timeout)
            attempts.append(attempt)
            if attempt.ok:
                row = upsert_company(
                    raw,
                    provider=provider,
                    careers_url=careers_template.format(token=token),
                    api_url=api_url,
                    tags=["resolved"],
                    sponsorship_policy="unknown",
                    added_by=added_by,
                )
                logger.info("Resolved company from name", name=raw, provider=provider, token=token)
                return ResolutionResult(resolved=True, name=raw, attempts=attempts, company=row)

    return ResolutionResult(resolved=False, name=raw, attempts=attempts)
