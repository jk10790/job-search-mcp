"""Three search-path bugs, driven through the real service/provider (HTTP stubbed).

A. A Greenhouse board embedded on a company's own site serves every job from one
   path and names it only by `?gh_jid=`; normalising dropped it, so one company's
   jobs collapsed into one URL.
B. Remote roles located in many European countries slipped past the foreign filter.
C. Which cross-posted copy won (and the merged location order) depended on
   thread completion order.
"""

from __future__ import annotations

import copy
import itertools

import pytest

from job_search_mcp.services import brief_service as bs
from job_search_mcp.services.discovery.ats_provider import dedupe_survivors
from job_search_mcp.services.discovery.posting_extractor import normalize_url
from job_search_mcp.storage import user_store

# Reuse the stubbed-HTTP world and fixtures from the cutoff tests.
from tests.test_search_cutoff import (  # noqa: F401
    API,
    US,
    _criteria,
    _job,
    _titles,
    board,
    service,
    user_id,
)

SHARED = "https://careers.example.com/jobs"


# ---------------------------------------------------------------------------
# A. gh_jid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://stripe.com/jobs/search?gh_jid=8138044", "https://stripe.com/jobs/search?gh_jid=8138044"),
        ("https://jobs.elastic.co/jobs?gh_jid=77&gh_jid=77", "https://jobs.elastic.co/jobs?gh_jid=77"),
        ("https://careers.nebius.com/?gh_jid=1", "https://careers.nebius.com/?gh_jid=1"),
        ("https://www.workato.com/careers?gh_jid=89#open-roles", "https://www.workato.com/careers?gh_jid=89"),
        ("https://x.com/jobs/?utm_source=a&gh_jid=5&gh_src=z", "https://x.com/jobs?gh_jid=5"),
        ("https://x.com/jobs?gh_jid=&gh_jid=6", "https://x.com/jobs?gh_jid=6"),
        # id already in the path: unchanged from before
        ("https://job-boards.greenhouse.io/robinhood/jobs/8189869?t=gh_src=&gh_jid=8189869",
         "https://job-boards.greenhouse.io/robinhood/jobs/8189869"),
        # no gh_jid / empty gh_jid: query still dropped
        ("https://x.com/jobs/1?utm_source=a#frag", "https://x.com/jobs/1"),
        ("https://x.com/jobs?gh_jid=", "https://x.com/jobs"),
        ("HTTPS://X.com/jobs/", "https://x.com/jobs"),
    ],
)
def test_normalize_url_keeps_only_the_job_identifying_param(url, expected):
    assert normalize_url(url) == expected


def test_distinct_gh_jid_on_a_shared_path_stay_distinct():
    assert normalize_url(f"{SHARED}?gh_jid=1") != normalize_url(f"{SHARED}?gh_jid=2")


def test_every_job_on_a_shared_path_is_returned_and_stored_as_its_own_role(board, service, user_id):
    board.feed = []
    for n in range(1, 5):
        job = _job(n, f"Backend Engineer Team{n}")
        job["absolute_url"] = f"{SHARED}?gh_jid={n}&utm_source=feed"
        board.feed.append(job)

    result = service.search_roles(user_id, _criteria(), None)

    assert sorted(_titles(result)) == [f"Backend Engineer Team{n}" for n in range(1, 5)]
    stored = user_store.list_discovered_roles_for_user(user_id, limit=50)
    assert sorted(r["canonical_url"] for r in stored) == [f"{SHARED}?gh_jid={n}" for n in range(1, 5)]
    assert sorted(r["job_title"] for r in stored) == [f"Backend Engineer Team{n}" for n in range(1, 5)]


def test_a_cached_structured_posting_under_the_old_bare_key_cannot_serve_another_job(board, service, user_id):
    # The old key was sha256(f"{bare_url}:{version}"); seed it with a *different* job.
    from job_search_mcp.storage.cache_store import get_cache_store

    old_key = service._structured_cache_key(SHARED)
    get_cache_store().put(
        "discover_structured_posting",
        old_key,
        {"job_title": "WRONG JOB", "canonical_url": SHARED},
        expires_at=service._expiry(24),
    )
    job = _job(7, "Backend Engineer Seven")
    job["absolute_url"] = f"{SHARED}?gh_jid=7"
    board.feed = [job]

    result = service.search_roles(user_id, _criteria(), None)

    assert _titles(result) == ["Backend Engineer Seven"]
    assert service._structured_cache_key(normalize_url(f"{SHARED}?gh_jid=7")) != old_key


# ---------------------------------------------------------------------------
# B. foreign remote segments
# ---------------------------------------------------------------------------

N8N = "Germany; Bosnia; Romania; Poland; Kosovo; Spain; Greece"
PRAGMATIKE = (
    "Ukraine; Czech Republic; Bosnia & Herzegovina; France / Paris; Malta; Türkiye; Montenegro; Romania"
)


@pytest.mark.parametrize(
    "location",
    [N8N, PRAGMATIKE, "Ukraine; Czech Republic; Albania; Slovenia", "Slovakia; Moldova", "Iceland; Luxembourg; Cyprus",
     "North Macedonia; Armenia; Belarus; Kazakhstan", "Bosnia and Herzegovina"],
)
def test_remote_roles_listing_only_foreign_countries_are_rejected(location):
    assert bs._foreign_remote_segments(location, ["new york"]) != []


@pytest.mark.parametrize(
    "location",
    ["Albania; United States", "Remote - Georgia", "Jersey City, NJ", "Beirut; Lebanon, PA", "Atlantis"],
)
def test_us_places_and_unknown_places_are_still_kept(location):
    assert bs._foreign_remote_segments(location, ["new york"]) == []


# ---------------------------------------------------------------------------
# C. deterministic cross-post winner
# ---------------------------------------------------------------------------


def _copy(n: int, loc: str, score: float = 10.0, dups=None):
    return {
        "company": "Acme", "title": "Site Reliability Engineer", "url": f"https://x/{n}",
        "locations": [loc], "location": loc, "prefilter_score": score,
        **({"duplicate_urls": dups} if dups else {}),
    }


def test_equal_score_cross_posts_resolve_identically_for_every_arrival_order():
    base = [_copy(3, "Toronto"), _copy(1, "Berlin"), _copy(2, "Remote (US)")]
    results = set()
    for perm in itertools.permutations(base):
        merged = dedupe_survivors([copy.deepcopy(s) for s in perm])
        assert len(merged) == 1
        results.add((merged[0]["url"], tuple(merged[0]["locations"]), merged[0]["location"], tuple(merged[0]["duplicate_urls"])))
    assert results == {("https://x/1", ("Berlin", "Remote (US)", "Toronto"), "Berlin; Remote (US); Toronto", ("https://x/2", "https://x/3"))}


def test_higher_score_still_beats_a_smaller_url():
    merged = dedupe_survivors([_copy(1, "A", 5.0), _copy(9, "B", 50.0), _copy(2, "C", 5.0)])
    assert [m["url"] for m in merged] == ["https://x/9"]
    assert merged[0]["locations"] == ["B", "A", "C"]


def test_the_same_job_is_saved_once_whatever_order_the_board_lists_it(board, service, user_id):
    copies = []
    for n, loc in ((101, "Remote - United States"), (102, "Remote - Canada"), (103, "Remote - Mexico")):
        job = _job(n, "Backend Engineer Xposted", loc)
        copies.append(job)
    seen = set()
    for perm in itertools.permutations(copies):
        board.feed = [copy.deepcopy(j) for j in perm]
        result = service.search_roles(user_id, _criteria(refresh=True), None)
        assert len(result["roles"]) == 1
        seen.add(result["roles"][0]["canonical_url"])
    assert seen == {"https://job-boards.greenhouse.io/northwind-labs/jobs/101"}
    stored = [r for r in user_store.list_discovered_roles_for_user(user_id, limit=50)]
    assert len(stored) == 1
