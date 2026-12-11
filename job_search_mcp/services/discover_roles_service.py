from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from html import unescape
from typing import Any, Iterable, Optional, Sequence
from urllib.parse import urlparse

from ..config import settings
from ..storage.cache_store import get_cache_store
from ..storage.resume_store import ResumeUnavailable
from ..storage.user_store import get_db_connection
from ..storage.user_store import (
    get_discovered_role_for_user,
    list_companies,
    list_discovered_role_feedback_for_user,
    list_discovered_roles_for_user,
    mark_discovered_role_opened_in_tailor_for_user,
    record_discovered_role_feedback_for_user,
    record_role_sighting,
    save_discovered_role_fit_for_user,
    save_or_merge_discovered_role_for_user,
    set_role_freshness,
    set_role_triage,
    update_discovered_role_inbox_state_for_user,
)
from ..utils.logger import logger
from ..utils.posting_age import newest_first_key
from .discovery.ats_provider import ATSAPIProvider, _infer_remote_mode
from .discovery.freshness import compute_freshness_for_roles
from .discovery.job_api_provider import get_public
from .discovery.posting_extractor import (
    extract_posting_from_html,
    normalize_url,
    relative_posted_label,
)
from .discovery.role_families import (
    ROLE_FAMILY_EXPANSIONS,
    classify_archetype,
    matched_family_variant,
)
from .discovery.source_catalog import SourceCatalogError, load_source_catalog, merge_company_rows
from ..llm.session_executor import PreparedTask, accept_completion, CompletionInvalid, prepare_task

DISCOVERY_PROMPT_VERSION = "v1"
# v2: extraction confidence is computed per posting instead of a flat 0.88, and
# matched_title_variant is populated on the ATS path. Structured postings cached
# under v1 carry the old flat value, so they must not be reused.
EXTRACTOR_VERSION = "v2"
DISCOVER_STATUS_REASONS = {"provider_missing": "Discover search is not configured on this instance."}


class DiscoverConfigError(RuntimeError):
    pass


@dataclass
class DiscoverSearchCriteria:
    search_intent: str = ""
    role_families: list[str] | None = None
    seniority: str = "any"
    remote_modes: list[str] | None = None
    include_locations: list[str] | None = None
    exclude_locations: list[str] | None = None
    must_have_keywords: list[str] | None = None
    avoid_keywords: list[str] | None = None
    # Narrows the fan-out to catalog entries carrying these tags. Empty means
    # the whole catalog, which is what every search did before.
    company_tags: list[str] | None = None
    prefer_visa_sponsorship: bool = False
    page_size: int = 20
    refresh: bool = False
    # The two fields
    # `CompiledBrief.to_search_criteria_kwargs` in brief_service.py has had no
    # home for since the brief was built. `hard_filters` is prose describing a
    # deterministic rule already enforced upstream by
    # `brief_service.evaluate_hard_filters` (see its TODO(integration) comment);
    # `research_questions` cannot be checked against posting text at all and is
    # informational only here. Neither is consumed by `_rank_role` or the ATS
    # gates below -- carrying them is what stops brief_service from losing the
    # information, not a promise that this dataclass acts on them yet.
    hard_filters: list[str] | None = None
    research_questions: list[str] | None = None

    def normalized(self) -> dict[str, Any]:
        def norm_text(value: str) -> str:
            return " ".join(str(value or "").strip().lower().split())

        def norm_list(values: Optional[Iterable[str]]) -> list[str]:
            return sorted({norm_text(item) for item in (values or []) if norm_text(item)})

        return {
            "search_intent": norm_text(self.search_intent),
            "role_families": [item for item in (self.role_families or []) if item],
            "seniority": norm_text(self.seniority) or "any",
            "remote_modes": norm_list(self.remote_modes),
            "include_locations": norm_list(self.include_locations),
            "exclude_locations": norm_list(self.exclude_locations),
            "must_have_keywords": norm_list(self.must_have_keywords),
            "avoid_keywords": norm_list(self.avoid_keywords),
            "company_tags": norm_list(self.company_tags),
            "prefer_visa_sponsorship": bool(self.prefer_visa_sponsorship),
            "page_size": max(1, min(int(self.page_size or settings.discover_max_display_results), settings.discover_max_display_results)),
            "refresh": bool(self.refresh),
            # Not fed through `norm_text`/`norm_list` like the keyword fields:
            # those are lowercase substring-matched against posting text, but
            # a hard filter or research question is prose meant for a human
            # (or a later model call) to read, and lowercasing/deduping by
            # normalized value would just as easily collapse two distinct
            # clauses that happen to normalize the same. Still consistent
            # with the other list fields in the one way that matters here:
            # blanks are dropped, and the original strings are preserved.
            "hard_filters": [str(item).strip() for item in (self.hard_filters or []) if str(item or "").strip()],
            "research_questions": [str(item).strip() for item in (self.research_questions or []) if str(item or "").strip()],
        }


class DiscoverRolesService:
    def __init__(self, provider=None):
        self.cache = get_cache_store()
        self.provider_error: str | None = None
        self.provider = provider or self._build_provider()

    def _build_provider(self):
        try:
            catalog = load_source_catalog()
        except SourceCatalogError as exc:
            self.provider_error = str(exc)
            logger.warning("Discovery ATS catalog unavailable", error=str(exc))
            return None
        try:
            catalog = merge_company_rows(catalog, list_companies(enabled=True))
        except Exception as exc:
            logger.warning("Added companies ignored", error=str(exc))
        return ATSAPIProvider(catalog=catalog, cache=self.cache)

    def get_status(self) -> dict[str, Any]:
        configured = bool(self.provider)
        return {
            "enabled": configured,
            "provider": getattr(self.provider, "name", "none"),
            "configured": configured,
            "reason": None if configured else self.provider_error or DISCOVER_STATUS_REASONS["provider_missing"],
        }

    def ensure_available(self) -> None:
        if not self.provider:
            raise DiscoverConfigError(self.provider_error or DISCOVER_STATUS_REASONS["provider_missing"])

    def _query_cache_key(self, user_id: int, normalized: dict[str, Any], compiled_brief: Any = None) -> str:
        catalog_hash = None
        if getattr(self.provider, "name", None) == "ats_api":
            # The effective catalog, so a newly added company is not hidden by
            # a cached query. (Fakes without `query_hash` fall back to the YAML one.)
            catalog_hash = getattr(self.provider, "query_hash", None) or getattr(self.provider, "catalog_hash", None)
        payload = json.dumps(
            {
                "user_id": user_id,
                # A refresh only skips the read; it must land on the key an
                # ordinary search reads, or that search keeps serving old results.
                "criteria": {key: value for key, value in normalized.items() if key != "refresh"},
                "role_expansion_version": settings.discover_role_expansion_version,
                "provider": self.provider.name if self.provider else "none",
                "catalog_hash": catalog_hash,
                # The brief's hard filters shape what a search returns, so a
                # different brief must not read another brief's cached ids.
                # None (no brief) is a distinct value from any brief.
                "brief": (
                    None
                    if compiled_brief is None
                    else json.dumps(getattr(compiled_brief, "raw", None), sort_keys=True, default=str)
                ),
            },
            sort_keys=True,
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def _page_cache_key(self, url: str) -> str:
        return sha256(normalize_url(url).encode("utf-8")).hexdigest()

    def _structured_cache_key(self, canonical_url: str) -> str:
        return sha256(f"{canonical_url}:{EXTRACTOR_VERSION}".encode("utf-8")).hexdigest()

    def _expiry(self, hours: int) -> str:
        return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()

    def _fetch_page(self, url: str) -> Optional[str]:
        cache_key = self._page_cache_key(url)
        cached = self.cache.get("discover_page_fetch", cache_key)
        if cached:
            return cached.get("html")
        response = get_public(url, headers={"User-Agent": "Mozilla/5.0 JobSearchMCP/0.1"}, timeout=20)
        response.raise_for_status()
        html = response.text
        self.cache.put(
            "discover_page_fetch",
            cache_key,
            {"url": normalize_url(url), "html": html},
            expires_at=self._expiry(settings.discover_posting_recent_ttl_hours),
        )
        return html

    def _structured_from_hit(self, hit: dict[str, Any], matched_title_variant: str | None) -> Optional[dict[str, Any]]:
        normalized_url = normalize_url(hit["url"])
        cache_key = self._structured_cache_key(normalized_url)
        cached = self.cache.get("discover_structured_posting", cache_key)
        if cached:
            return cached
        html = self._fetch_page(hit["url"])
        if not html:
            return None
        extracted = extract_posting_from_html(hit["url"], html, matched_title_variant=matched_title_variant)
        if len(extracted.raw_text) < settings.discover_min_extracted_text_chars:
            return None
        if extracted.extraction_confidence < 0.35:
            return None
        payload = {
            "canonical_url": extracted.canonical_url,
            "source_urls": extracted.source_urls,
            "source_domain": extracted.source_domain,
            "company": extracted.company,
            "job_title": extracted.job_title,
            "matched_title_variant": extracted.matched_title_variant,
            "location": extracted.location,
            "remote_mode": extracted.remote_mode,
            "employment_type": extracted.employment_type,
            "apply_url": extracted.apply_url,
            "posted_at": extracted.posted_at,
            "posted_label": extracted.posted_label or relative_posted_label(extracted.posted_at) or "Date unavailable",
            "date_confidence": extracted.date_confidence,
            "archetype": extracted.archetype,
            "extraction_confidence": extracted.extraction_confidence,
            "raw_text": extracted.raw_text,
            "raw_text_hash": extracted.raw_text_hash,
            "source_quality": extracted.source_quality,
        }
        ttl_hours = settings.discover_posting_recent_ttl_hours
        if extracted.posted_at:
            try:
                posted_dt = datetime.fromisoformat(extracted.posted_at.replace("Z", "+00:00"))
                if datetime.now(timezone.utc) - posted_dt > timedelta(days=14):
                    ttl_hours = settings.discover_posting_stale_ttl_hours
            except ValueError:
                pass
        else:
            ttl_hours = settings.discover_posting_recent_ttl_hours
        self.cache.put(
            "discover_structured_posting",
            cache_key,
            payload,
            expires_at=self._expiry(ttl_hours),
        )
        canonical_cache_key = self._structured_cache_key(payload["canonical_url"])
        if canonical_cache_key != cache_key:
            self.cache.put(
                "discover_structured_posting",
                canonical_cache_key,
                payload,
                expires_at=self._expiry(ttl_hours),
            )
        return payload

    def _clean_text(self, value: str) -> str:
        text = re.sub(r"<[^>]+>", " ", str(value or ""))
        text = unescape(text)
        return re.sub(r"\s+", " ", text).strip()

    def _ats_extraction_confidence(self, stub: dict[str, Any], description_text: str) -> float:
        """How complete this stub actually is, per field the ranker depends on.

        A flat constant here made the two confidence terms in the ranking
        formula dead weight: every ATS row scored the same 0.88, so the +10
        and the -25 could never separate two candidates. An unhydrated stub
        with no confirmed location is genuinely less trustworthy than a fully
        resolved one, and now scores like it.
        """
        score = 0.45
        if description_text:
            score += 0.15
            if len(description_text) >= 1200:
                score += 0.10
        if stub.get("locations") or stub.get("location"):
            score += 0.10
        if stub.get("posted_at"):
            score += 0.10
        if stub.get("company") and stub.get("title"):
            score += 0.05
        if stub.get("hydration_skipped"):
            score -= 0.20
        return round(max(0.0, min(1.0, score)), 2)

    def _structured_from_ats_stub(
        self,
        stub: dict[str, Any],
        criteria: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        description_text = self._clean_text(stub.get("description_text") or stub.get("description_html") or "")
        # The variant the title actually states, so the ranking bonus for
        # "matched the family expansion" can fire on this path at all -- it was
        # hardcoded to None, leaving that term unreachable for every ATS row.
        families = (criteria or {}).get("role_families") or None
        matched = matched_family_variant(str(stub.get("title") or ""), families)
        matched_variant = matched[1] if matched else None
        if len(description_text) >= settings.discover_min_extracted_text_chars:
            canonical_url = normalize_url(stub["url"])
            raw_text_hash = sha256(description_text.encode("utf-8")).hexdigest()
            remote_mode = str(stub.get("remote_mode") or "unknown")
            payload = {
                "canonical_url": canonical_url,
                "source_urls": sorted(
                    {
                        canonical_url,
                        *(normalize_url(url) for url in [stub.get("apply_url"), stub.get("url")] if url),
                        # Regional cross-posts collapsed by the provider; keeping
                        # them means a later search matching a different copy
                        # merges into this row instead of creating a duplicate.
                        *(normalize_url(url) for url in (stub.get("duplicate_urls") or []) if url),
                    }
                ),
                "source_domain": stub.get("source_domain") or urlparse(stub["url"]).netloc.lower(),
                "company": stub.get("company") or "",
                "job_title": stub.get("title") or "",
                "matched_title_variant": matched_variant,
                "location": stub.get("location") or "",
                "remote_mode": remote_mode,
                "employment_type": stub.get("employment_type") or "unknown",
                "apply_url": stub.get("apply_url") or stub["url"],
                "posted_at": stub.get("posted_at"),
                "posted_label": relative_posted_label(stub.get("posted_at")) or "Date unavailable",
                "date_confidence": "provider",
                "archetype": self._cheap_archetype(description_text, matched_variant, stub.get("title") or ""),
                "extraction_confidence": self._ats_extraction_confidence(stub, description_text),
                "raw_text": description_text,
                "raw_text_hash": raw_text_hash,
                "source_quality": "public_ats",
                "sponsorship_policy": str(stub.get("sponsorship_policy") or "unknown"),
                "compensation": stub.get("compensation"),
                # The ATS's own posting id (see `ats_provider._extract_req_id`),
                # threaded through so `search_roles` can record it on the
                # sighting it writes for this poll. None for providers/boards
                # with no stable id -- never synthesized here either.
                "req_id": stub.get("req_id"),
            }
            cache_key = self._structured_cache_key(canonical_url)
            self.cache.put(
                "discover_structured_posting",
                cache_key,
                payload,
                expires_at=self._expiry(settings.discover_posting_recent_ttl_hours),
            )
            return payload
        extracted = self._structured_from_hit({"url": stub["url"]}, matched_variant)
        if not extracted:
            return None
        extracted["company"] = stub.get("company") or extracted.get("company")
        extracted["job_title"] = stub.get("title") or extracted.get("job_title")
        extracted["location"] = stub.get("location") or extracted.get("location")
        extracted["remote_mode"] = stub.get("remote_mode") or extracted.get("remote_mode")
        extracted["employment_type"] = stub.get("employment_type") or extracted.get("employment_type")
        extracted["apply_url"] = stub.get("apply_url") or extracted.get("apply_url")
        extracted["source_quality"] = "public_ats"
        extracted["sponsorship_policy"] = str(stub.get("sponsorship_policy") or "unknown")
        extracted["compensation"] = stub.get("compensation") or extracted.get("compensation")
        extracted["req_id"] = stub.get("req_id") or extracted.get("req_id")
        if not extracted.get("source_domain"):
            extracted["source_domain"] = stub.get("source_domain") or urlparse(stub["url"]).netloc.lower()
        return extracted

    def _cheap_archetype(self, text: str, matched_title_variant: str | None, title: str = "") -> str:
        """Role family for a posting, deciding on the title before the body.

        A matched title variant is already a title statement, so it is treated
        as one. See `classify_archetype` for why the body cannot lead.
        """
        return classify_archetype(f"{matched_title_variant or ''} {title or ''}".strip(), text)

    def _keyword_hits(self, text: str, values: list[str]) -> list[str]:
        haystack = text.lower()
        return [value for value in values if value and value in haystack]

    def _posted_bonus(self, posted_at: str | None) -> int:
        if not posted_at:
            return -10
        try:
            dt = datetime.fromisoformat(posted_at.replace("Z", "+00:00"))
        except ValueError:
            return -10
        age_days = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).days
        if age_days <= 7:
            return 15
        if age_days <= 30:
            return 8
        if age_days <= 90:
            return 0
        # Boards keep evergreen and abandoned requisitions listed for years.
        # Flat-scoring everything past 30 days let a four-year-old posting rank
        # alongside one from last week, so age keeps costing beyond that.
        if age_days <= 180:
            return -15
        if age_days <= 365:
            return -35
        return -60

    # Ladder codes, mapped to the bands this module reasons about. Companies do
    # not agree on these — Google L5, Meta E5 and Amazon SDE III all sit around
    # senior, while an L5 at a smaller shop can mean principal — so this is a
    # best-effort reading of the common convention, applied only when a title
    # states no word band. A word ("Staff Software Engineer (L4)") always wins.
    _LEVEL_CODE_BANDS = [
        ("principal", [r"\b[lel]7\b", r"\bic6\b", r"\blevel 7\b", r"\b(?:sde|swe|se)\s*(?:v|5)\b"]),
        ("staff", [r"\b[le]6\b", r"\bic5\b", r"\blevel 6\b", r"\b(?:sde|swe|se)\s*(?:iv|4)\b"]),
        ("senior", [r"\b[le]5\b", r"\bic4\b", r"\blevel 5\b", r"\b(?:sde|swe|se)\s*(?:iii|3)\b"]),
        ("mid", [r"\b[le]4\b", r"\bic3\b", r"\blevel 4\b", r"\b(?:sde|swe|se)\s*(?:ii|2)\b"]),
        ("junior", [r"\b[le][23]\b", r"\bic[12]\b", r"\blevel [23]\b", r"\b(?:sde|swe|se)\s*(?:i|1)\b"]),
    ]

    # People management, as distinct from the word "manager". A product manager
    # manages a product, and on a `product_technical_product` search is exactly
    # what was asked for, so a bare \bmanager\b cannot be the test.
    _PEOPLE_MANAGEMENT_TITLE = re.compile(
        r"\b(?:engineering|software|development|technical|data|platform|infrastructure|ml|ai|security|qa)\s+manager\b"
        r"|\bmanager,?\s+(?:engineering|software|development|data|platform|infrastructure|ml|ai)\b"
        r"|\b(?:senior|group|general)\s+manager\b"
        r"|\bdirector\b|\bhead of\b|\bvp\b|\bvice president\b",
        re.IGNORECASE,
    )

    def _is_people_management_title(self, title: str) -> bool:
        return bool(self._PEOPLE_MANAGEMENT_TITLE.search(str(title or "")))

    def _infer_seniority(self, title: str, text: str) -> str:
        haystack = f"{title} {text}".lower()
        patterns = [
            ("director", [r"\bdirector\b", r"\bhead of\b", r"\bvp\b", r"\bvice president\b"]),
            ("manager", [r"\bmanager\b", r"\bmgr\b"]),
            ("principal", [r"\bprincipal\b", r"\bdistinguished\b"]),
            ("staff", [r"\bstaff\b"]),
            ("senior", [r"\bsenior\b", r"\bsr\.?\b", r"\blead\b"]),
            ("mid", [r"\bmid\b", r"\bmid-level\b"]),
            ("junior", [r"\bjunior\b", r"\bentry\b", r"\bassociate\b", r"\bintern\b"]),
        ]
        for band, band_patterns in patterns:
            if any(re.search(pattern, haystack) for pattern in band_patterns):
                return band

        # Only the title carries a ladder code reliably. Body text mentions
        # other roles' levels ("reports to an L6"), so scanning it misreads them.
        title_only = title.lower()
        for band, band_patterns in self._LEVEL_CODE_BANDS:
            if any(re.search(pattern, title_only) for pattern in band_patterns):
                return band
        # Bare roman numerals, which used to read as "mid" whatever they meant.
        if re.search(r"\biii\b", title_only):
            return "senior"
        if re.search(r"\bii\b", title_only):
            return "mid"
        return "unknown"

    def _infer_sponsorship_signal(self, role: dict[str, Any]) -> str:
        policy = str(role.get("sponsorship_policy") or "unknown").lower()
        if policy in {"yes", "supported", "available"}:
            return "yes"
        if policy in {"no", "not_supported", "unavailable"}:
            return "no"

        haystack = f"{role.get('job_title') or ''} {role.get('raw_text') or ''}".lower()
        positive_patterns = [
            r"\bvisa sponsorship\b",
            r"\bsponsorship available\b",
            r"\bsponsor work authorization\b",
            r"\bh-?1b\b",
            r"\bopt\b",
        ]
        negative_patterns = [
            r"\bno visa sponsorship\b",
            r"\bunable to sponsor\b",
            r"\bwill not sponsor\b",
            r"\bwithout sponsorship\b",
            r"\bmust be authorized to work\b",
            r"\bno employer sponsorship\b",
        ]
        if any(re.search(pattern, haystack) for pattern in negative_patterns):
            return "no"
        if any(re.search(pattern, haystack) for pattern in positive_patterns):
            return "yes"
        return "unknown"

    def _rank_role(self, role: dict[str, Any], normalized: dict[str, Any]) -> tuple[float, list[str], list[str]]:
        score = 0.0
        matched_filters: list[str] = []
        blockers: list[str] = list(role.get("possible_blockers") or [])
        archetype = role.get("archetype") or "unknown"
        if archetype in normalized["role_families"]:
            score += 60
            matched_filters.append(archetype)
        if role.get("matched_title_variant") and any(
            role["matched_title_variant"] in ROLE_FAMILY_EXPANSIONS.get(family, [])
            for family in normalized["role_families"]
        ):
            score += 20
            matched_filters.append(role["matched_title_variant"])

        requested_remote = set(normalized["remote_modes"])
        actual_remote = str(role.get("remote_mode") or "unknown")
        # Locations arrive as a "; "-joined list. Judge each one separately: a
        # role open in both "US Remote" and "Dublin" is reachable, and scanning
        # the joined string would penalise it for the Dublin listing.
        candidate_locations = [
            part.strip() for part in str(role.get("location") or "").split(";") if part.strip()
        ] or [""]
        surviving_locations = [
            candidate
            for candidate in candidate_locations
            if not self._keyword_hits(candidate.lower(), normalized["exclude_locations"])
        ]
        location_blob = " ".join(
            filter(None, [" ".join(surviving_locations or candidate_locations), str(role.get("raw_text") or "")[:600]])
        ).lower()
        include_hits = self._keyword_hits(location_blob, normalized["include_locations"])
        # Hits from the location field alone. `include_hits` also reads the top of
        # the posting body, which is fine for a recall bonus but far too loose to
        # decide that an onsite role satisfies a remote-only search: almost any US
        # posting mentions the country somewhere in its first 600 characters.
        location_include_hits = self._keyword_hits(
            " ".join(surviving_locations or candidate_locations).lower(),
            normalized["include_locations"],
        )
        # Only an outright block counts: every location the role offers is excluded.
        exclude_hits = (
            []
            if surviving_locations
            else self._keyword_hits(" ".join(candidate_locations).lower(), normalized["exclude_locations"])
        )
        if requested_remote:
            if actual_remote in requested_remote:
                score += 15
                matched_filters.append(actual_remote)
            elif actual_remote != "unknown":
                # A work-mode mismatch is always a mismatch. Being in a city the
                # search wants makes it commutable, so it costs less -- but it no
                # longer costs nothing, which let onsite roles outrank the remote
                # ones a remote-only search actually asked for.
                score -= 20 if location_include_hits else 40
                blockers.append(f"{actual_remote} remote mode")
        if normalized["include_locations"]:
            if include_hits:
                score += 10
                matched_filters.extend(include_hits)
        else:
            score += 10
        if exclude_hits:
            score -= 50
            blockers.extend(exclude_hits)

        raw_text = str(role.get("raw_text") or "").lower()
        must_hits = self._keyword_hits(raw_text, normalized["must_have_keywords"])
        avoid_hits = self._keyword_hits(raw_text, normalized["avoid_keywords"])
        score += min(30, len(must_hits) * 10)
        score -= min(60, len(avoid_hits) * 20)
        matched_filters.extend(must_hits)
        blockers.extend(avoid_hits)

        score += self._posted_bonus(role.get("posted_at"))
        source_quality = role.get("source_quality")
        if source_quality == "company_public":
            score += 10
        elif source_quality == "public_ats":
            score += 8
        elif source_quality == "aggregator":
            score -= 15

        confidence = float(role.get("extraction_confidence") or 0.0)
        if confidence >= 0.85:
            score += 10
        elif confidence < 0.5:
            score -= 25

        requested_seniority = normalized.get("seniority") or "any"
        # Management leaks into IC searches: seniority scoring below only runs for
        # an explicit band, so with "any" a "Senior Manager, Data Engineering"
        # ranked top on an IC search. Skipped when management is what was asked
        # for, and when the product family (where "manager" is an IC title) is.
        if (
            requested_seniority not in {"manager", "director"}
            and "product_technical_product" not in normalized["role_families"]
            and self._is_people_management_title(role.get("job_title") or "")
        ):
            score -= 30
            blockers.append("people management role")
        inferred_seniority = self._infer_seniority(
            str(role.get("job_title") or ""),
            str(role.get("raw_text") or "")[:1200],
        )
        if requested_seniority != "any":
            seniority_order = {
                "junior": 0,
                "mid": 1,
                "senior": 2,
                "staff": 3,
                "principal": 4,
                "manager": 5,
                "director": 6,
            }
            requested_rank = seniority_order.get(requested_seniority)
            inferred_rank = seniority_order.get(inferred_seniority)
            if inferred_seniority == requested_seniority:
                score += 18
                matched_filters.append(requested_seniority)
            elif requested_rank is not None and inferred_rank is not None:
                if inferred_rank < requested_rank:
                    score -= 35
                    blockers.append(f"{inferred_seniority} seniority")
                elif inferred_rank == requested_rank + 1:
                    score += 8
                    matched_filters.append(inferred_seniority)
        if normalized.get("prefer_visa_sponsorship"):
            sponsorship_signal = self._infer_sponsorship_signal(role)
            if sponsorship_signal == "yes":
                score += 16
                matched_filters.append("visa sponsorship")
            elif sponsorship_signal == "no":
                score -= 24
                blockers.append("likely no visa sponsorship")
        return score, list(dict.fromkeys(matched_filters)), list(dict.fromkeys(blockers))[:4]

    def _fallback_enrichment(self, role: dict[str, Any]) -> dict[str, Any]:
        text = str(role.get("raw_text") or "")
        summary_source = re.sub(r"\s+", " ", text).strip()
        short = summary_source[:240].rsplit(" ", 1)[0].strip() if summary_source else ""
        if short and not short.endswith("."):
            short += "."
        seniority = self._infer_seniority(str(role.get("job_title") or ""), text)
        return {
            "id": role["canonical_url"],
            "tldr": short or f"{role.get('job_title', 'Role')} at {role.get('company', 'Unknown company')}.",
            "archetype": self._cheap_archetype(text, role.get("matched_title_variant"), str(role.get("job_title") or "")),
            "seniority": seniority,
            "remote_mode": role.get("remote_mode") or "unknown",
            "possible_blockers": list(role.get("possible_blockers") or [])[:4],
        }

    def search_roles(
        self,
        user_id: int,
        criteria: DiscoverSearchCriteria,
        compiled_brief: Any = None,
    ) -> dict[str, Any]:
        self.ensure_available()
        # Cheap (indexed on expires_at) and the only thing that reclaims feed
        # rows for companies no later search happens to look up again.
        if self.cache.sweep_expired():
            self.cache.reclaim_space()
        normalized = criteria.normalized()
        if not normalized["search_intent"] and not normalized["role_families"]:
            raise ValueError("Add search intent or at least one role family.")

        search_key = self._query_cache_key(user_id, normalized, compiled_brief)
        warnings: list[str] = []
        cached_entry = None if normalized["refresh"] else self.cache.peek("discover_query", search_key, include_expired=True)
        cached = cached_entry["payload"] if cached_entry and not cached_entry["is_expired"] else None
        stale_cached = cached_entry["payload"] if cached_entry else None
        if cached:
            roles = [
                role
                for role_id in cached.get("role_ids", [])[: normalized["page_size"]]
                if (role := get_discovered_role_for_user(user_id, int(role_id)))
            ]
            return {
                "search_key": search_key,
                "result_source": "cache",
                "warnings": cached.get("warnings", []),
                "roles": roles,
            }

        # Stubs the brief rejected before ranking, by url so each counts once.
        early_rejected: dict[str, str] = {}
        try:
            structured = self._search_ats_structured(
                normalized, self._brief_stub_filter(compiled_brief, early_rejected)
            )
        except Exception as exc:
            if stale_cached:
                warnings.append("Showing previous results because live search failed.")
                roles = [
                    role
                    for role_id in stale_cached.get("role_ids", [])[: normalized["page_size"]]
                    if (role := get_discovered_role_for_user(user_id, int(role_id)))
                ]
                return {
                    "search_key": search_key,
                    "result_source": "stale_cache_fallback",
                    "warnings": warnings,
                    "roles": roles,
                }
            raise exc

        # The brief's hard filters also run on the structured roles as the
        # final check. The provider has already applied them to its stubs
        # before spending its hydration budget and before its survivor cap
        # (`early_rejected`), so the cap is not used up on rejected roles; this
        # pass catches what a stub's own fields could not show.
        if compiled_brief is not None:
            from .brief_service import filter_roles

            partition = filter_roles(compiled_brief, structured)
            structured = partition["accepted"]
            clause_names = [*early_rejected.values(), *(entry.get("clause") for entry in partition["rejected"])]
            if clause_names:
                clauses: dict[str, int] = {}
                for name in clause_names:
                    clause = str(name or "a brief clause")
                    clauses[clause] = clauses.get(clause, 0) + 1
                summary = "; ".join(f"{count} for {clause}" for clause, count in sorted(clauses.items()))
                warnings.append(f"Dropped {len(clause_names)} by your brief: {summary}")
                logger.info("Brief hard filters applied", dropped=len(clause_names), kept=len(structured))

        ranked = []
        for role in structured:
            score, matched_filters, blockers = self._rank_role(role, normalized)
            ranked.append(
                {
                    **role,
                    "rank_score": score,
                    "matched_filters": matched_filters,
                    "possible_blockers": blockers,
                }
            )
        ranked.sort(
            key=lambda role: (
                -float(role.get("rank_score") or 0.0),
                newest_first_key(role.get("posted_at")),
                str(role.get("company") or "").lower(),
                str(role.get("job_title") or "").lower(),
            )
        )
        ranked = ranked[: settings.discover_max_survivors]
        enriched = [{**role, **self._fallback_enrichment(role)} for role in ranked]

        sighting_source = getattr(self.provider, "name", None) or "unknown"
        stored_roles = []
        for role in enriched:
            role_payload = {
                **role,
                "archetype": role.get("archetype") or self._cheap_archetype(role.get("raw_text") or "", role.get("matched_title_variant"), str(role.get("job_title") or "")),
                "short_tldr": str(role.get("tldr") or role.get("short_tldr") or "").strip(),
                "last_scraped_at": datetime.now(timezone.utc).isoformat(),
                "last_ranked_at": datetime.now(timezone.utc).isoformat(),
            }
            stored = save_or_merge_discovered_role_for_user(user_id, role_payload)
            try:
                # One sighting per role per poll: `req_id` and
                # `raw_text_hash` are what let `freshness.py` tell a genuine
                # repost or body rewrite apart from an ordinary re-fetch. A
                # role the store just accepted is the product working; a
                # failure recording the sighting for it must not undo that.
                record_role_sighting(
                    stored["id"],
                    sighting_source,
                    body_hash=role_payload.get("raw_text_hash"),
                    req_id=role_payload.get("req_id"),
                )
            except Exception as exc:
                logger.warning(
                    "Failed to record role sighting; search result is unaffected",
                    role_id=stored.get("id"),
                    error=str(exc),
                )
            stored_roles.append(stored)

        try:
            # Batched over everything this poll touched (not just the page
            # returned below) so `board_duplicates` sees the widest possible
            # comparison pool. Freshness is evidence decorating a search that
            # already succeeded, never a reason to lose the results
            # themselves -- see freshness.py's module docstring.
            freshness_by_role = compute_freshness_for_roles(stored_roles)
            for role_id, evidence in freshness_by_role.items():
                set_role_freshness(role_id, evidence)
        except Exception as exc:
            logger.warning(
                "Failed to compute/persist freshness for this sweep; results are unaffected",
                error=str(exc),
            )

        stored_roles.sort(
            key=lambda role: (
                0 if role.get("inbox_state") == "shortlisted" else 1,
                -float(role.get("rank_score") or 0.0),
                newest_first_key(role.get("posted_at")),
                str(role.get("company") or "").lower(),
                str(role.get("job_title") or "").lower(),
            )
        )
        stored_roles = stored_roles[: normalized["page_size"]]

        self.cache.put(
            "discover_query",
            search_key,
            {"role_ids": [role["id"] for role in stored_roles], "warnings": warnings},
            expires_at=self._expiry(settings.discover_query_cache_hours),
        )
        return {
            "search_key": search_key,
            "result_source": "fresh_search",
            "warnings": warnings,
            "roles": stored_roles,
        }

    def _brief_stub_filter(self, compiled_brief: Any, rejected: dict[str, str]):
        """Predicate for `fetch_stubs`: the brief's hard filters on a stub's own fields.

        Returns None without a brief. A rejected stub's clause is recorded in
        `rejected` (by url). The verdict is never stricter than the final one on
        the structured role, so a field the stub does not have yet is not judged:
        - a stub still needing hydration has no resolved location, and
          hydration can replace the feed's, so location and mode are blanked;
        - a body shorter than the extraction minimum is not what the structured
          role will carry (it is then fetched from the page), so must-have
          keywords are skipped and avoid keywords see the title only.
        """
        if compiled_brief is None:
            return None
        from .brief_service import evaluate_hard_filters

        without_must_have = replace(compiled_brief, must_have_keywords=[])

        def accept(stub: dict[str, Any]) -> bool:
            body = self._clean_text(stub.get("description_text") or stub.get("description_html") or "")
            has_body = len(body) >= settings.discover_min_extracted_text_chars
            hydrated = not stub.get("needs_hydration")
            role = {
                "job_title": stub.get("title"),
                "location": stub.get("location") if hydrated else "",
                "remote_mode": _infer_remote_mode(stub) if hydrated else "",
                "raw_text": body if has_body else "",
            }
            verdict = evaluate_hard_filters(compiled_brief if has_body else without_must_have, role)
            if not verdict.accepted:
                rejected[str(stub.get("url"))] = verdict.clause
            return verdict.accepted

        return accept

    def _search_ats_structured(self, normalized: dict[str, Any], stub_filter=None) -> list[dict[str, Any]]:
        # The ATS provider carries job bodies in the feed itself and bounds its
        # own detail fetches, so this is sized off the survivor budget rather
        # than a per-search fetch cap -- there is no separate search-and-scrape
        # request to throttle here.
        # Only passed when there is a filter, so providers without the
        # parameter (test fakes, other sources) are called as before.
        extra = {"stub_filter": stub_filter} if stub_filter else {}
        stubs = self.provider.fetch_stubs(normalized, settings.discover_max_survivors, **extra)
        structured: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        attempted = failed = 0
        for stub in stubs:
            normalized_url = normalize_url(stub["url"])
            if normalized_url in seen_urls:
                continue
            seen_urls.add(normalized_url)
            attempted += 1
            try:
                posting = self._structured_from_ats_stub(stub, normalized)
            except Exception as exc:
                # One unreachable posting (a 403 on its page, say) must not
                # abort the sweep over the rest.
                failed += 1
                last_error = exc
                logger.warning("Skipping posting that failed to load", url=stub.get("url"), error=str(exc))
                continue
            if not posting:
                continue
            posting["matched_filters"] = list(dict.fromkeys([*(stub.get("matched_filters") or []), *(posting.get("matched_filters") or [])]))
            posting["archetype"] = posting.get("archetype") or self._cheap_archetype(posting["raw_text"], posting.get("matched_title_variant"), posting.get("job_title") or "")
            structured.append(posting)
            if len(structured) >= settings.discover_max_survivors:
                break
        if failed and failed == attempted:
            # Nothing loaded at all: that is an outage, not one bad page, so let
            # `search_roles` fall back to its stale cache.
            raise last_error
        return structured

    def list_roles(
        self,
        user_id: int,
        inbox_state: str = "active",
        search: str | None = None,
        limit: int = 50,
        sort: str = "default",
        evaluated_only: bool = False,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return list_discovered_roles_for_user(
            user_id,
            inbox_state=inbox_state,
            search=search,
            limit=limit,
            sort=sort,
            evaluated_only=evaluated_only,
            offset=offset,
        )

    def get_role_detail(self, user_id: int, role_id: int) -> Optional[dict[str, Any]]:
        role = get_discovered_role_for_user(user_id, role_id)
        if not role:
            return None
        role["feedback_events"] = list_discovered_role_feedback_for_user(user_id, role_id, limit=5)
        return role

    def get_analytics(self, user_id: int) -> dict[str, Any]:
        conn = get_db_connection()
        try:
            role_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_roles,
                    SUM(CASE WHEN inbox_state = 'shortlisted' THEN 1 ELSE 0 END) AS shortlisted_roles,
                    SUM(CASE WHEN inbox_state = 'dismissed' THEN 1 ELSE 0 END) AS dismissed_roles,
                    SUM(CASE WHEN fit_score IS NOT NULL THEN 1 ELSE 0 END) AS fit_evaluated_roles,
                    SUM(CASE WHEN opened_in_tailor_at IS NOT NULL THEN 1 ELSE 0 END) AS opened_in_tailor_roles
                FROM discovered_roles
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            feedback_rows = conn.execute(
                """
                SELECT decision, reasons_json, COUNT(*) AS count
                FROM discovered_role_feedback
                WHERE user_id = ?
                GROUP BY decision, reasons_json
                ORDER BY count DESC
                """,
                (user_id,),
            ).fetchall()
            decision_counts: dict[str, int] = {}
            reason_counts: dict[str, int] = {}
            for row in feedback_rows:
                decision_counts[row["decision"]] = decision_counts.get(row["decision"], 0) + int(row["count"] or 0)
                for reason in json.loads(row["reasons_json"] or "[]"):
                    reason_counts[reason] = reason_counts.get(reason, 0) + int(row["count"] or 0)

            # 'fit_evaluated' records that a role was scored, not that the user
            # expressed a preference, so it stays out of the total that gates
            # suggestions — otherwise checking fit alone would unlock them.
            feedback_total = sum(
                count for decision, count in decision_counts.items() if decision != "fit_evaluated"
            )
            restored_count = decision_counts.get("restored", 0)
            dismissal_count = decision_counts.get("not_relevant", 0)
            restore_rate = round((restored_count / dismissal_count) * 100, 1) if dismissal_count else 0.0

            recent_cutoff = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
            repeated_reason_rows = conn.execute(
                """
                SELECT reasons_json, COUNT(*) AS count
                FROM discovered_role_feedback
                WHERE user_id = ? AND created_at >= ? AND decision = 'not_relevant'
                GROUP BY reasons_json
                ORDER BY count DESC
                """,
                (user_id, recent_cutoff),
            ).fetchall()
            repeated_reasons: list[dict[str, Any]] = []
            for row in repeated_reason_rows:
                reasons = json.loads(row["reasons_json"] or "[]")
                for reason in reasons:
                    repeated_reasons.append({"reason": reason, "count": int(row["count"] or 0)})
            repeated_reasons.sort(key=lambda item: (-item["count"], item["reason"]))

            return {
                "feedback_total": feedback_total,
                "decision_counts": decision_counts,
                "reason_counts": [{"reason": key, "count": value} for key, value in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))],
                "repeated_reasons_last_90_days": repeated_reasons[:10],
                "restore_rate_percent": restore_rate,
                "funnel": {
                    "discovered_roles": int(role_counts["total_roles"] or 0),
                    "shortlisted_roles": int(role_counts["shortlisted_roles"] or 0),
                    "dismissed_roles": int(role_counts["dismissed_roles"] or 0),
                    "fit_evaluated_roles": int(role_counts["fit_evaluated_roles"] or 0),
                    "opened_in_tailor_roles": int(role_counts["opened_in_tailor_roles"] or 0),
                },
            }
        finally:
            conn.close()

    def shortlist_role(self, user_id: int, role_id: int, comment: str | None = None) -> dict[str, Any]:
        role = update_discovered_role_inbox_state_for_user(user_id, role_id, "shortlisted")
        record_discovered_role_feedback_for_user(user_id, role_id, "shortlisted", [], comment)
        return role

    def dismiss_role(self, user_id: int, role_id: int, reasons: list[str], comment: str | None = None) -> dict[str, Any]:
        role = update_discovered_role_inbox_state_for_user(user_id, role_id, "dismissed")
        record_discovered_role_feedback_for_user(user_id, role_id, "not_relevant", reasons, comment)
        return role

    def restore_role(self, user_id: int, role_id: int) -> dict[str, Any]:
        role = update_discovered_role_inbox_state_for_user(user_id, role_id, "discovered")
        record_discovered_role_feedback_for_user(user_id, role_id, "restored", [], None)
        return role

    # -- Fit in the caller's session: start_role_fit / continue_role_fit --
    #
    # The MCP `fit_prepare`/`fit_record` tools use these. They drive
    # `build_fit_pipeline()` through the resumable spine
    # (`job_search_mcp/pipelines/resumable.py`), which suspends on EVERY model
    # call in turn -- resume.parse and jd.analyze included, not just
    # fit.evaluate -- so a single `fit_prepare` call may hand back a
    # `resume.parse` or `jd.analyze` question first, tied together across calls
    # by the `run_id` `resumable.start_fit` mints.

    def start_role_fit(self, user_id: int, role_id: int, *, resume_text: str):
        """Begin a resumable fit run for one discovered role; persists only once it finishes."""
        from ..pipelines import resumable
        from ..pipelines.context import FitRequest, PipelineServices

        role = get_discovered_role_for_user(user_id, role_id)
        if not role:
            raise KeyError("Role not found")

        jd_text = (role.get("raw_text") or "").strip()
        if not jd_text:
            raise ResumeUnavailable(
                "This role has no stored job description text to evaluate. Open the posting instead.",
                code="no_jd_text",
            )

        request = FitRequest(
            jd_text=jd_text,
            company=role.get("company") or "",
            job_title=role.get("job_title") or "",
            job_url=role.get("apply_url") or role.get("canonical_url"),
            resume_text=resume_text,
            local_user_id=user_id,
            discovered_role_id=role_id,
        )
        result = resumable.start_fit(request, PipelineServices(llm_service=None), user_id=user_id)
        if isinstance(result, resumable.Finished):
            return self._persist_role_fit_result(user_id, role_id, result)
        return result

    def _persist_role_fit_result(self, user_id: int, role_id: int, result) -> dict[str, Any]:
        """Persist a `resumable.Finished` fit run: save the evaluation and log `fit_evaluated` feedback."""
        from ..pipelines.serialization import serialize_evaluation

        evaluation_dict = serialize_evaluation(result.context.evaluation)
        updated = save_discovered_role_fit_for_user(user_id, role_id, evaluation_dict)
        record_discovered_role_feedback_for_user(user_id, role_id, "fit_evaluated", [], None)
        return {"role": updated, "evaluation": evaluation_dict}

    def continue_role_fit(
        self,
        user_id: int,
        role_id: int,
        run_id: str,
        prepare_token: str,
        completion: str,
    ):
        """Answer one pending completion of a `start_role_fit` run; persist only once it finishes.

        Verifies `run_id` actually belongs to this user and this role before
        touching it (a run started for someone else's role must never be
        advanceable by a mismatched call), then delegates to
        `resumable.resume`. Returns `resumable.Suspended` again if the run
        needs another completion (the caller should render that exactly as
        `start_role_fit`'s own `Suspended` and keep going), or the persisted
        `{"role": ..., "evaluation": ...}` dict once `resumable.resume` reaches
        `resumable.Finished`.
        """
        from ..pipelines import resumable
        from ..pipelines.context import PipelineServices

        row = resumable.get_run(run_id)
        if row is None:
            raise resumable.RunNotFound(f"No pipeline run {run_id!r}")
        if row.get("pipeline") != "evaluate_fit":
            raise ValueError(f"Pipeline run {run_id!r} is not a fit run (pipeline={row.get('pipeline')!r})")
        if row.get("user_id") is not None and int(row["user_id"]) != int(user_id):
            raise PermissionError(f"Pipeline run {run_id!r} does not belong to this user")
        run_role_id = ((row.get("context") or {}).get("request") or {}).get("discovered_role_id")
        if run_role_id is not None and int(run_role_id) != int(role_id):
            raise ValueError(f"Pipeline run {run_id!r} was started for role {run_role_id}, not role {role_id}")

        services = PipelineServices(llm_service=None)
        result = resumable.resume(run_id, prepare_token, completion, services)
        if isinstance(result, resumable.Suspended):
            return result
        return self._persist_role_fit_result(user_id, role_id, result)

    # -- Session-first triage: prepare_triage / record_triage ---------

    def prepare_triage(
        self,
        user_id: int,
        role_ids: Sequence[int],
        core_domain: str,
        centrality_test: str,
    ) -> PreparedTask:
        """Render `discover.triage` over a batch of the user's own roles.

        `core_domain` / `centrality_test` come from the caller's compiled
        search brief (`brief.compile`'s output). Resolving *which* brief is
        active is the MCP layer's job, not this service's -- this method only
        renders the prompt once told what they are. A `role_id` that does not
        belong to `user_id`, or does not exist, is silently dropped rather
        than raising, so one bad id does not sink triage for the rest of a
        batch; `record_triage`'s exact-id-set check is what then stops a
        caller from quietly getting fewer verdicts back than it thinks it
        asked for.
        """
        roles = [role for role_id in role_ids if (role := get_discovered_role_for_user(user_id, role_id))]
        if not roles:
            raise ValueError("No roles found for the given role_ids")

        postings = json.dumps(
            [
                {
                    "id": role["id"],
                    "company": role.get("company") or "",
                    "job_title": role.get("job_title") or "",
                    "text": str(role.get("raw_text") or "")[:2000],
                }
                for role in roles
            ]
        )

        return prepare_task(
            "discover.triage",
            core_domain=core_domain,
            centrality_test=centrality_test,
            postings=postings,
        )

    def record_triage(
        self,
        user_id: int,
        role_ids: Sequence[int],
        prepare_token: str,
        completion: str,
        *,
        brief_version: int | None = None,
    ) -> dict[str, Any]:
        """Validate a batch of triage verdicts and persist them via `set_role_triage`.

        Two checks beyond `accept_completion`'s own JSON-shape validation, both
        named explicitly in the plan's acceptance criteria: the verdict ids
        must be *exactly* the batch `prepare_triage` was rendered for (no
        fewer, no more, no substitutions -- `role_ids` is the batch actually
        prepared, supplied by the caller since a prepare token alone does not
        carry it), and every verdict other than "unclear" must carry the quote
        `discover.triage.md` rule 3 requires. A verdict with no supporting
        quote is an assertion, not evidence, and is refused rather than
        stored.
        """
        payload = accept_completion(prepare_token, completion)
        verdicts = payload.get("verdicts") if isinstance(payload, dict) else None
        if not isinstance(verdicts, list) or not verdicts:
            raise CompletionInvalid("discover.triage completion has no verdicts")

        expected_ids = {int(role_id) for role_id in role_ids}
        parsed_verdicts: list[tuple[int, str, str, str]] = []
        seen_ids: set[int] = set()
        for entry in verdicts:
            if not isinstance(entry, dict):
                raise CompletionInvalid("discover.triage verdict is not an object")
            try:
                verdict_id = int(entry.get("id"))
            except (TypeError, ValueError):
                raise CompletionInvalid(f"discover.triage verdict has a non-integer id: {entry.get('id')!r}")
            seen_ids.add(verdict_id)
            verdict = str(entry.get("verdict") or "").strip().lower()
            quote = entry.get("quote")
            quote_text = str(quote).strip() if quote not in (None, "") else ""
            if verdict != "unclear" and not quote_text:
                raise CompletionInvalid(
                    f"discover.triage verdict '{verdict}' for role {verdict_id} has no supporting quote"
                )
            parsed_verdicts.append((verdict_id, verdict, quote_text, str(entry.get("reason") or "")))

        if seen_ids != expected_ids:
            missing = sorted(expected_ids - seen_ids)
            extra = sorted(seen_ids - expected_ids)
            raise CompletionInvalid(
                "discover.triage verdicts do not match the prepared batch "
                f"(missing: {missing}, unexpected: {extra})"
            )

        results = [
            set_role_triage(
                user_id,
                verdict_id,
                verdict,
                reason,
                quote=quote_text or None,
                brief_version=brief_version,
            )
            for verdict_id, verdict, quote_text, reason in parsed_verdicts
        ]
        return {"roles": results}

    def _fit_summary(self, role: dict[str, Any]) -> Optional[dict[str, Any]]:
        if role.get("fit_score") is None:
            return None
        return {
            **(role.get("fit_evaluation") or {}),
            "score": role.get("fit_score"),
            "should_apply": role.get("fit_should_apply"),
            "evaluated_at": role.get("fit_evaluated_at"),
        }

    def open_in_tailor(self, user_id: int, role_id: int) -> dict[str, Any]:
        role = get_discovered_role_for_user(user_id, role_id)
        if not role:
            raise KeyError("Role not found")
        if role.get("inbox_state") == "dismissed":
            raise PermissionError("Restore this role before opening it in Tailor.")
        updated = mark_discovered_role_opened_in_tailor_for_user(user_id, role_id)
        return {
            "discover_seed": {
                "discovered_role_id": updated["id"],
                "company": updated.get("company") or "",
                "job_title": updated.get("job_title") or "",
                "job_url": updated.get("apply_url") or updated.get("canonical_url"),
                "jd_text": updated.get("raw_text") or "",
                "posted_at": updated.get("posted_at"),
                "posted_label": updated.get("posted_label") or "Date unavailable",
                "source_domain": updated.get("source_domain") or urlparse(updated.get("canonical_url") or "").netloc.lower(),
                "apply_url": updated.get("apply_url"),
                "location": updated.get("location") or "",
                "remote_mode": updated.get("remote_mode") or "unknown",
                "compensation": updated.get("compensation"),
                "extraction_confidence": updated.get("extraction_confidence"),
                "fit_evaluation": self._fit_summary(updated),
            }
        }
