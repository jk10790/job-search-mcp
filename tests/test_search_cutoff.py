"""The search path's four ordering/cutoff bugs, driven through the real code.

The real `DiscoverRolesService` and the real `ATSAPIProvider` run end to end;
only HTTP is stubbed (one Greenhouse board, its per-posting detail endpoint and
the public job pages).

1. The brief's hard filters apply before the survivor cap and the hydration
   budget, not after them.
2. Equal scores: the newest posting wins, compared as instants (the strings mix
   offsets), and undated ones come last.
3. A refresh lands on the key an ordinary search reads.
4. One posting that fails to load skips that posting, not the whole sweep.
"""

from __future__ import annotations

import copy
import socket
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
import requests

from job_search_mcp.config import settings
from job_search_mcp.services import brief_service as bs
from job_search_mcp.services.discover_roles_service import DiscoverRolesService, DiscoverSearchCriteria
from job_search_mcp.services.discovery.ats_provider import ATSAPIProvider
from job_search_mcp.services.discovery.source_catalog import (
    SourceCatalog,
    TrackedCompany,
)
from job_search_mcp.storage import user_store
from job_search_mcp.storage.cache_store import get_cache_store
from tests.test_brief_service import COMPILE_PAYLOAD

API = "https://boards-api.greenhouse.io/v1/boards/northwind-labs/jobs"
BODY = "Own our event-driven order pipeline end to end, on Kafka and Kubernetes. " * 8
US = "Remote - United States"
ABROAD = "Romania (Remote)"


def _brief(**overrides):
    payload = copy.deepcopy(COMPILE_PAYLOAD)
    payload.update(
        seniority="any",
        title_positive=[],
        title_negative=[],
        remote_modes=["remote", "hybrid", "onsite"],
        include_locations=[],
        exclude_locations=[],
        must_have_keywords=[],
        avoid_keywords=[],
    )
    payload.update(overrides)
    return bs._compiled_brief_from_payload(payload)


def _job(job_id: int, title: str, location: str | None = US, *, body: bool = True, posted: str | None = None):
    job = {
        "id": job_id,
        "title": title,
        "absolute_url": f"https://job-boards.greenhouse.io/northwind-labs/jobs/{job_id}",
    }
    if location:
        job["location"] = {"name": location}
    if body:
        job["content"] = BODY
    if posted:
        job["first_published"] = posted
    return job


class Board:
    """The stubbed HTTP world: one board feed, its detail endpoint, the job pages."""

    def __init__(self):
        self.feed: list[dict] = []
        self.details: dict[int, dict] = {}  # job id -> detail payload; absent -> 403
        self.fetched: list[str] = []

    def get(self, url, headers=None, timeout=None, **kwargs):
        self.fetched.append(url)
        response = Mock()
        response.status_code = 200
        response.is_redirect = False
        response.headers = {}
        if url == API:
            response.json = Mock(return_value={"jobs": self.feed})
        elif url.startswith(API + "/") and int(url.rsplit("/", 1)[1]) in self.details:
            response.json = Mock(return_value=self.details[int(url.rsplit("/", 1)[1])])
        else:  # a detail endpoint or job page that refuses us
            response.status_code = 403
            response.raise_for_status = Mock(side_effect=requests.HTTPError("403 Forbidden"))
            return response
        response.raise_for_status = Mock()
        return response

    def detail_fetches(self) -> list[str]:
        return [url for url in self.fetched if url.startswith(API + "/")]


@pytest.fixture
def board(monkeypatch):
    world = Board()
    monkeypatch.setattr(requests, "get", world.get)
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]
    )
    return world


@pytest.fixture
def user_id():
    return {"id": user_store.LOCAL_USER_ID}["id"]


@pytest.fixture
def service():
    company = TrackedCompany(
        name="Northwind Labs",
        enabled=True,
        provider="greenhouse",
        careers_url="https://job-boards.greenhouse.io/northwind-labs",
        api_url=API,
        tags=[],
        sponsorship_policy="unknown",
    )
    catalog = SourceCatalog(
        version=1,
        tracked_companies=[company],
        catalog_hash="cutoff-test",
        source_path="test.yml",
    )
    return DiscoverRolesService(provider=ATSAPIProvider(catalog=catalog, cache=get_cache_store()))


def _criteria(**overrides) -> DiscoverSearchCriteria:
    kwargs = {"search_intent": "backend engineer", "role_families": ["software_engineering"]}
    kwargs.update(overrides)
    return DiscoverSearchCriteria(**kwargs)


def _titles(result) -> list[str]:
    return [role["job_title"] for role in result["roles"]]


# ---------------------------------------------------------------------------
# 1. the brief applies before the cap and before the hydration budget
# ---------------------------------------------------------------------------


def test_brief_rejects_do_not_crowd_acceptable_roles_out_of_the_cap(board, service, user_id, monkeypatch):
    monkeypatch.setattr(settings, "discover_max_survivors", 5)
    # 30 rejected roles outrank (newer than) the 3 acceptable ones at equal score.
    board.feed = [
        _job(100 + n, f"Backend Engineer R{n:02d}", ABROAD, posted=f"2026-12-10T{n % 24:02d}:00:00+00:00")
        for n in range(30)
    ] + [_job(200 + n, f"Backend Engineer OK{n}", US, posted="2026-12-01T00:00:00+00:00") for n in range(3)]

    result = service.search_roles(user_id, _criteria(), _brief(include_locations=["new york"]))

    assert sorted(_titles(result)) == [f"Backend Engineer OK{n}" for n in range(3)]
    # Every drop is counted exactly once, early drops included.
    assert len(result["warnings"]) == 1
    assert result["warnings"][0].startswith("Dropped 30 by your brief: 30 for ")


def test_brief_rejects_do_not_spend_the_hydration_budget(board, service, user_id, monkeypatch):
    monkeypatch.setattr(settings, "discover_max_hydration_fetches", 3)
    # The rejected stubs are first in the feed, so an unfiltered budget goes to them.
    board.feed = [_job(100 + n, f"Backend Engineer Intern {n}", body=False) for n in range(10)] + [
        _job(200 + n, f"Backend Engineer Good{n}", body=False) for n in range(3)
    ]
    board.details = {200 + n: {"content": BODY, "location": {"name": US}} for n in range(3)}
    board.details.update({100 + n: {"content": BODY, "location": {"name": US}} for n in range(10)})

    result = service.search_roles(user_id, _criteria(), _brief(title_negative=["intern"]))

    assert sorted(_titles(result)) == [f"Backend Engineer Good{n}" for n in range(3)]
    assert sorted(board.detail_fetches()) == sorted(f"{API}/{200 + n}" for n in range(3))
    assert len(result["warnings"]) == 1
    assert result["warnings"][0].startswith("Dropped 10 by your brief: 10 for ")


def test_an_unhydrated_stub_is_not_rejected_for_data_it_lacks(board, service, user_id):
    # No location and no body in the feed: neither the include-locations list nor
    # the must-have keywords can be judged until the detail page has been read.
    board.feed = [_job(1, "Backend Engineer Lacking", location=None, body=False)]
    board.details = {1: {"content": BODY, "location": {"name": "New York, NY"}}}

    result = service.search_roles(
        user_id, _criteria(), _brief(include_locations=["new york"], must_have_keywords=["kafka"])
    )

    assert board.detail_fetches() == [f"{API}/1"]
    assert _titles(result) == ["Backend Engineer Lacking"]
    assert result["warnings"] == []


def test_an_unhydrated_stub_is_still_rejected_once_hydration_shows_it_is_out(board, service, user_id):
    board.feed = [_job(1, "Backend Engineer Wrongplace", location=None, body=False)]
    board.details = {1: {"content": BODY, "location": {"name": "Berlin, Germany"}}}

    result = service.search_roles(user_id, _criteria(), _brief(include_locations=["new york"]))

    assert _titles(result) == []
    assert result["warnings"][0].startswith("Dropped 1 by your brief")


# ---------------------------------------------------------------------------
# 2. newest first, compared as instants, undated last
# ---------------------------------------------------------------------------


def test_equal_scores_go_newest_first_across_time_zones_and_undated_last(board, service, user_id, monkeypatch):
    monkeypatch.setattr(settings, "discover_max_survivors", 3)
    now = datetime.now(timezone.utc)

    def stamp(hours_ago: float, offset_hours: int, fmt: str = "%Y-%m-%dT%H:%M:%S") -> str:
        moment = (now - timedelta(hours=hours_ago)).astimezone(timezone(timedelta(hours=offset_hours)))
        sign = "+" if offset_hours >= 0 else "-"
        return f"{moment.strftime(fmt)}{sign}{abs(offset_hours):02d}:00"

    # Newest first by instant. In +9 the 2h-old posting's wall clock is the
    # latest string of all, so a string sort cannot get this order.
    expected = ["Backend Engineer A", "Backend Engineer B", "Backend Engineer C"]
    board.feed = [
        _job(1, "Backend Engineer D", posted=stamp(5, -5)),
        _job(2, "Backend Engineer Undated", posted=None),
        _job(3, "Backend Engineer C", posted=stamp(4, 0)),
        _job(4, "Backend Engineer B", posted=stamp(3, -8)),
        _job(5, "Backend Engineer A", posted=stamp(2, 9)),
        _job(6, "Backend Engineer E", posted=stamp(6, 0)),
    ]

    result = service.search_roles(user_id, _criteria(), None)

    assert _titles(result) == expected  # the newest three survived the cap, newest first


def test_undated_roles_sort_after_dated_ones(board, service, user_id):
    board.feed = [
        _job(1, "Backend Engineer Undated", posted=None),
        _job(2, "Backend Engineer Dated", posted=(datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()),
    ]

    result = service.search_roles(user_id, _criteria(), None)

    assert _titles(result) == ["Backend Engineer Dated", "Backend Engineer Undated"]


# ---------------------------------------------------------------------------
# 3. refresh and the query cache
# ---------------------------------------------------------------------------


def test_a_refresh_populates_the_cache_an_ordinary_search_reads(board, service, user_id):
    board.feed = [_job(1, "Backend Engineer One", posted="2026-12-10T00:00:00+00:00")]
    first = service.search_roles(user_id, _criteria(), None)
    assert first["result_source"] == "fresh_search"
    assert _titles(first) == ["Backend Engineer One"]

    # The board changed; an explicit refresh has to see it and overwrite the entry.
    board.feed.append(_job(2, "Backend Engineer Two", posted="2026-12-09T00:00:00+00:00"))
    refreshed = service.search_roles(user_id, _criteria(refresh=True), None)
    assert refreshed["result_source"] == "fresh_search"
    assert sorted(_titles(refreshed)) == ["Backend Engineer One", "Backend Engineer Two"]

    fetches = len(board.fetched)
    plain = service.search_roles(user_id, _criteria(), None)
    assert plain["result_source"] == "cache"
    assert sorted(_titles(plain)) == ["Backend Engineer One", "Backend Engineer Two"]
    assert len(board.fetched) == fetches
    assert plain["search_key"] == refreshed["search_key"] == first["search_key"]


def test_a_refresh_with_no_prior_search_is_served_to_the_next_plain_search(board, service, user_id):
    board.feed = [_job(1, "Backend Engineer One", posted="2026-12-10T00:00:00+00:00")]
    refreshed = service.search_roles(user_id, _criteria(refresh=True), None)
    assert refreshed["result_source"] == "fresh_search"

    plain = service.search_roles(user_id, _criteria(), None)
    assert plain["result_source"] == "cache"
    assert _titles(plain) == ["Backend Engineer One"]


# ---------------------------------------------------------------------------
# 4. one bad posting does not kill the sweep
# ---------------------------------------------------------------------------


def test_one_posting_that_returns_403_is_skipped_and_the_rest_are_returned(board, service, user_id):
    # Job 1 has no body anywhere (detail and page both 403); 2 and 3 are fine.
    board.feed = [
        _job(1, "Backend Engineer Blocked", body=False),
        _job(2, "Backend Engineer Fine2"),
        _job(3, "Backend Engineer Fine3"),
    ]

    result = service.search_roles(user_id, _criteria(), None)

    assert sorted(_titles(result)) == ["Backend Engineer Fine2", "Backend Engineer Fine3"]


def test_when_every_posting_fails_the_search_still_raises(board, service, user_id):
    board.feed = [_job(1, "Backend Engineer Blocked1", body=False), _job(2, "Backend Engineer Blocked2", body=False)]

    with pytest.raises(requests.HTTPError):
        service.search_roles(user_id, _criteria(), None)


def test_when_every_posting_fails_the_stale_cache_is_still_served(board, service, user_id, monkeypatch):
    from job_search_mcp.storage.cache_store import SQLiteCacheStore

    # Entries are written already expired and not swept, so only the stale
    # fallback can serve them.
    monkeypatch.setattr(settings, "discover_query_cache_hours", -1)
    monkeypatch.setattr(settings, "discover_ats_feed_ttl_minutes", -1)
    monkeypatch.setattr(SQLiteCacheStore, "sweep_expired", lambda self: 0)
    board.feed = [_job(1, "Backend Engineer Fine")]
    assert _titles(service.search_roles(user_id, _criteria(), None)) == ["Backend Engineer Fine"]

    board.feed = [_job(2, "Backend Engineer Blocked", body=False)]
    result = service.search_roles(user_id, _criteria(), None)

    assert result["result_source"] == "stale_cache_fallback"
    assert _titles(result) == ["Backend Engineer Fine"]
