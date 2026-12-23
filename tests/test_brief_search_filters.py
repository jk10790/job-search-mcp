"""Two search-correctness fixes around the accepted brief.

1. The query cache is keyed on the brief, so switching briefs cannot serve the
   previous brief's results (driven through the real `discover_search` tool;
   only the ATS HTTP layer and the "which brief is active" lookup are stubbed).
2. `evaluate_hard_filters` holds remote roles located abroad to a brief whose
   places are all in the US, without ever rejecting a location it cannot place.
"""

from __future__ import annotations

import copy
from unittest.mock import Mock

import pytest
import requests

from job_search_mcp.config import settings
from job_search_mcp.services import brief_service as bs
from job_search_mcp.services.discover_roles_service import DiscoverRolesService
from job_search_mcp.services.brief_service import evaluate_hard_filters
from job_search_mcp.storage import user_store
from job_search_mcp.storage.cache_store import SQLiteCacheStore
from tests.test_brief_service import COMPILE_PAYLOAD
from job_search_mcp.tools import discover as discover_tools
from job_search_mcp.tools import common

API = "https://boards-api.greenhouse.io/v1/boards/northwind-labs/jobs"
BODY = "<p>Own our event-driven order pipeline end to end, on Kafka and Kubernetes. </p>" * 6


def _posting(post_id: int, title: str, location: str) -> dict:
    return {
        "id": post_id,
        "title": title,
        "absolute_url": f"https://job-boards.greenhouse.io/northwind-labs/jobs/{post_id}",
        "location": {"name": location},
        "updated_at": "2026-12-01T12:00:00Z",
        "first_published": "2026-12-01T12:00:00Z",
        "content": BODY,
    }


POSTINGS = [
    _posting(1, "Staff Backend Engineer", "Remote - United States"),
    _posting(2, "Staff Software Engineer", "Romania (Remote)"),
]


def _brief(include_locations, remote_modes=("remote",)):
    payload = copy.deepcopy(COMPILE_PAYLOAD)
    payload.update(
        title_positive=[],
        title_negative=[],
        must_have_keywords=[],
        avoid_keywords=[],
        remote_modes=list(remote_modes),
        include_locations=include_locations,
    )
    return bs._compiled_brief_from_payload(payload)


BRIEF_A = _brief([])  # no places: nothing narrows remote roles
BRIEF_B = _brief(["new york"])  # US places only: Romania (Remote) must go


def _resp(payload):
    r = Mock()
    r.ok = True
    r.status_code = 200
    r.json = Mock(return_value=payload)
    r.raise_for_status = Mock()
    return r


@pytest.fixture
def search(monkeypatch):
    user_store.upsert_company(
        "Northwind Labs",
        provider="greenhouse",
        careers_url="https://job-boards.greenhouse.io/northwind-labs",
        api_url=API,
        tags=["resolved"],
        added_by="session",
    )
    fetches: list[str] = []

    def get(url, headers=None, timeout=None, **kwargs):
        fetches.append(url)
        return _resp({"jobs": POSTINGS if url == API else []})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", lambda *a, **k: _resp({"jobPostings": []}))
    active = {"brief": None}
    monkeypatch.setattr(common, "_brief_service", lambda: Mock(get_active_compiled=lambda uid: active["brief"])
    )

    def run():
        return discover_tools.discover_search(
            search_intent="staff backend", role_families=["software_engineering"], seniority="staff"
        )

    run.active = active
    run.fetches = fetches
    return run


def test_switching_to_a_stricter_brief_does_not_serve_the_old_results(search):
    search.active["brief"] = BRIEF_A
    first = search()
    assert "Romania (Remote)" in first and "Remote - United States" in first

    search.active["brief"] = BRIEF_B
    second = search()
    assert "source: fresh_search" in second
    assert "Romania (Remote)" not in second
    assert "Remote - United States" in second


def test_the_same_brief_twice_still_hits_the_cache(search):
    search.active["brief"] = BRIEF_B
    assert "source: fresh_search" in search()
    fetched = search.fetches.count(API)
    assert "source: cache" in search()
    assert search.fetches.count(API) == fetched


def test_a_failed_live_search_after_switching_does_not_serve_the_old_briefs_results(search, monkeypatch):
    # Entries are written already expired and not swept, so only the stale
    # fallback can serve them.
    monkeypatch.setattr(settings, "discover_query_cache_hours", -1)
    monkeypatch.setattr(SQLiteCacheStore, "sweep_expired", lambda self: 0)
    search.active["brief"] = BRIEF_A
    assert "Romania (Remote)" in search()

    def boom(self, normalized, stub_filter=None):
        raise RuntimeError("feeds down")

    monkeypatch.setattr(DiscoverRolesService, "_search_ats_structured", boom)
    search.active["brief"] = BRIEF_B
    with pytest.raises(RuntimeError):
        search()
    # The brief that did succeed still falls back to its own stale results.
    search.active["brief"] = BRIEF_A
    assert "source: stale_cache_fallback" in search()


def test_a_brief_and_no_brief_have_distinct_keys():
    service = DiscoverRolesService.__new__(DiscoverRolesService)
    service.provider = Mock(spec=["name"])
    service.provider.name = "other"
    norm = {"q": 1}
    keys = {
        service._query_cache_key(1, norm, None),
        service._query_cache_key(1, norm, BRIEF_A),
        service._query_cache_key(1, norm, BRIEF_B),
    }
    assert len(keys) == 3
    assert service._query_cache_key(1, norm, BRIEF_B) == service._query_cache_key(1, norm, _brief(["new york"]))


# ---------------------------------------------------------------------------
# remote roles located abroad
# ---------------------------------------------------------------------------

US_BRIEF = _brief(["new york", "san francisco", "remote"])


def _verdict(brief, location, remote_mode="remote"):
    return evaluate_hard_filters(
        brief, {"job_title": "Staff Engineer", "location": location, "remote_mode": remote_mode}
    )


@pytest.mark.parametrize(
    "location",
    [
        "Romania (Remote)",
        "Remote; EMEA",
        "India; Remote",
        "Remote Poland; Remote Spain",
        "Poland; Portugal; London",
        "Remote - Canada",
        "Toronto, ON, CA, Canada",
        "Berlin, DE, Germany",
        "Bangalore, IN, India",
        "Remote | Germany | France",
    ],
)
def test_remote_roles_only_abroad_are_rejected(location):
    verdict = _verdict(US_BRIEF, location)
    assert not verdict.accepted, location
    assert "outside the brief's places" in verdict.reason


@pytest.mark.parametrize(
    "location",
    [
        "United States; London",
        "Remote",
        "New York; San Francisco",
        "Remote, US; Toronto",
        "Paris, TX",
        "Dublin, OH",
        "Santa Fe, New Mexico",
        "Georgia",
        "Remote - AMER",
        "Remote - Worldwide",
        "Remote - Narnia",
        "Remote - North America",
        "Remote; Berlin; Austin, TX",
    ],
)
def test_remote_roles_with_a_us_marker_or_unknown_place_are_kept(location):
    assert _verdict(US_BRIEF, location).accepted, location


def test_a_rejection_cites_the_location_clause():
    verdict = _verdict(US_BRIEF, "Remote - Canada")
    assert verdict.clause == bs._find_clause(US_BRIEF, ["include", "location", "remote"], "")
    assert "location" in verdict.clause


@pytest.mark.parametrize("include", [[], ["remote"], ["remote", "hybrid"]])
def test_a_brief_naming_no_specific_place_does_not_filter_remote_roles(include):
    assert _verdict(_brief(include), "Romania (Remote)").accepted


def test_the_onsite_path_is_unchanged():
    assert not _verdict(US_BRIEF, "London", remote_mode="onsite").accepted
    any_mode = _brief(["new york"], ("remote", "hybrid", "onsite"))
    assert _verdict(any_mode, "New York, NY", remote_mode="onsite").accepted
    assert not _verdict(any_mode, "Romania", remote_mode="hybrid").accepted
    assert not _verdict(any_mode, "Romania (Remote)", remote_mode="onsite").accepted


@pytest.mark.parametrize("remote_mode", ["onsite", "hybrid", "Not specified", "unknown"])
@pytest.mark.parametrize(
    "location",
    ["Remote; United States", "Remote US", "Denver; Austin; Remote", "Santa Monica, CA; Remote - US",
     "Bengaluru, India; Remote, New York, United States"],
)
def test_a_location_that_lists_remote_is_held_to_the_remote_rules(location, remote_mode):
    brief = _brief(["boston", "remote"], ())
    assert _verdict(brief, location, remote_mode=remote_mode).accepted, location


def test_listing_remote_does_not_admit_what_the_brief_rules_out():
    assert not _verdict(_brief(["boston", "remote"], ()), "Romania (Remote)", remote_mode="onsite").accepted
    assert not _verdict(_brief(["boston", "remote"], ()), "Denver, CO", remote_mode="onsite").accepted
    assert not _verdict(_brief(["boston"], ("onsite",)), "Denver; Remote", remote_mode="onsite").accepted
    assert not _verdict(_brief(["boston"], ()), "Denver; Remote", remote_mode="onsite").accepted
