"""A company resolved by `company_add` must be polled by the next `discover_search`.

The wiring tests drive the real MCP functions end to end and stub only the HTTP
layer (the board probe for `company_add`, the ATS feeds for `discover_search`).
Everything between -- the `companies` table, `DiscoverRolesService._build_provider`,
the merge, both cache keys -- is the real code.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from job_search_mcp.llm import session_executor  # noqa: F401  (imported for parity with the MCP tests)
from job_search_mcp.services.discover_roles_service import DiscoverRolesService
from job_search_mcp.services.discovery import company_resolver
from job_search_mcp.services.discovery.source_catalog import (
    SourceCatalog,
    TrackedCompany,
    load_source_catalog,
    merge_company_rows,
)
from job_search_mcp.storage import user_store
from job_search_mcp.storage.cache_store import get_cache_store
from job_search_mcp.tools import discover as discover_tools
from job_search_mcp.tools import companies as companies_tools

ADDED_URL = "https://job-boards.greenhouse.io/northwind-labs"
ADDED_API = "https://boards-api.greenhouse.io/v1/boards/northwind-labs/jobs"


# ---------------------------------------------------------------------------
# merge rules (pure)
# ---------------------------------------------------------------------------


def _co(name="Acme", *, enabled=True, provider="greenhouse", api_url=None) -> TrackedCompany:
    slug = name.lower().replace(" ", "-")
    return TrackedCompany(
        name=name,
        enabled=enabled,
        provider=provider,
        careers_url=f"https://job-boards.greenhouse.io/{slug}",
        api_url=api_url or f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs",
        tags=[],
        sponsorship_policy="unknown",
    )


def _catalog(*companies: TrackedCompany) -> SourceCatalog:
    return SourceCatalog(
        version=1,
        tracked_companies=list(companies),
        catalog_hash="yaml-hash",
        source_path="test.yml",
    )


def _row(name="Newco", **overrides) -> dict:
    slug = name.lower().replace(" ", "-")
    row = {
        "name": name,
        "enabled": True,
        "provider": "greenhouse",
        "careers_url": f"https://job-boards.greenhouse.io/{slug}",
        "api_url": f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs",
        "tags": ["resolved"],
        "sponsorship_policy": "unknown",
    }
    row.update(overrides)
    return row


def _names(catalog: SourceCatalog) -> list[str]:
    return [company.name for company in catalog.tracked_companies]


def test_merge_adds_a_valid_row_and_leaves_the_original_catalog_untouched():
    original = _catalog(_co("Acme"))
    before = list(original.tracked_companies)

    merged = merge_company_rows(original, [_row("Newco")])

    assert _names(merged) == ["Acme", "Newco"]
    assert merged is not original
    assert original.tracked_companies == before and _names(original) == ["Acme"]
    assert original.added_companies_hash == ""
    # The feed-cache hash is untouched; only the query hash moves.
    assert merged.catalog_hash == original.catalog_hash == "yaml-hash"
    assert merged.query_hash != original.query_hash


def test_merge_with_nothing_to_add_returns_the_same_catalog():
    original = _catalog(_co("Acme"))
    assert merge_company_rows(original, []) is original
    assert merge_company_rows(original, [_row("Off", enabled=False)]) is original
    assert original.query_hash == original.catalog_hash


def test_merge_query_hash_changes_with_the_added_companies():
    original = _catalog(_co("Acme"))
    one = merge_company_rows(original, [_row("Newco")])
    two = merge_company_rows(original, [_row("Newco"), _row("Other")])
    assert len({original.query_hash, one.query_hash, two.query_hash}) == 3


@pytest.mark.parametrize(
    "row",
    [
        _row("acme"),  # same name as an enabled curated entry, differently cased
        _row("Newco", api_url="https://boards-api.greenhouse.io/v1/boards/acme/jobs"),  # same api_url
        _row("Newco", enabled=False),
        {"name": "Bare Research Co", "enabled": True, "provider": None, "careers_url": None, "api_url": None},
        _row("Newco", provider="myats"),  # not a provider this app can read
        _row("Newco", api_url=""),
        _row("Newco", careers_url=""),
        _row("", provider="greenhouse"),
    ],
    ids=["dup-name", "dup-api-url", "disabled", "bare", "unsupported-provider", "no-api", "no-careers", "no-name"],
)
def test_merge_skips_rows_that_must_not_join(row):
    original = _catalog(_co("Acme"))
    assert merge_company_rows(original, [row]) is original


def test_a_disabled_curated_entry_does_not_block_an_explicit_add_and_yields_no_duplicate():
    original = _catalog(_co("Acme", enabled=False))

    merged = merge_company_rows(original, [_row("Acme", api_url="https://boards-api.greenhouse.io/v1/boards/acme/jobs")])

    assert _names(merged) == ["Acme", "Acme"]
    enabled = merged.supported_companies()
    assert [c.name for c in enabled] == ["Acme"], "a search must poll the company once"


def test_merge_dedupes_the_rows_among_themselves():
    merged = merge_company_rows(_catalog(_co("Acme")), [_row("Newco"), _row("NEWCO"), _row("Third", api_url=_row("Newco")["api_url"])])
    assert _names(merged) == ["Acme", "Newco"]


# ---------------------------------------------------------------------------
# wiring: company_add -> discover_search, through the real MCP functions
# ---------------------------------------------------------------------------


def _json_response(payload, status=200):
    response = Mock()
    response.ok = 200 <= status < 300
    response.status_code = status
    response.json = Mock(return_value=payload)
    response.raise_for_status = Mock()
    return response


_ADDED_POSTING = {
    "id": 9001,
    "title": "Staff Backend Engineer",
    "absolute_url": "https://job-boards.greenhouse.io/northwind-labs/jobs/9001",
    "location": {"name": "Remote - United States"},
    "updated_at": "2026-12-01T12:00:00Z",
    "first_published": "2026-12-01T12:00:00Z",
    "content": (
        "<p>Own our event-driven order pipeline end to end: the Kafka topics behind it and the "
        "Kubernetes platform it runs on. </p>" * 6
    ),
}


@pytest.fixture(autouse=True)
def _wiring_env(monkeypatch):
    user = {"id": user_store.LOCAL_USER_ID}

    def _no_network(*args, **kwargs):
        raise AssertionError(f"unstubbed network call: {args[:1]}")

    monkeypatch.setattr(requests, "get", _no_network)
    monkeypatch.setattr(requests, "post", _no_network)
    return user


class _Network:
    """Records every GET and serves the added board; every other feed is empty."""

    def __init__(self, *, serve_added_board: bool):
        self.serve_added_board = serve_added_board
        self.urls: list[str] = []

    def get(self, url, headers=None, timeout=None, **kwargs):
        self.urls.append(url)
        if url == ADDED_API and self.serve_added_board:
            return _json_response({"jobs": [_ADDED_POSTING]})
        return _json_response({"jobs": []})

    def post(self, url, json=None, headers=None, timeout=None, **kwargs):
        self.urls.append(url)
        return _json_response({"jobPostings": []})

    def count(self, url: str) -> int:
        return self.urls.count(url)


def _search() -> str:
    return discover_tools.discover_search(
        search_intent="staff backend", role_families=["software_engineering"], seniority="staff"
    )


def test_company_add_then_discover_search_polls_the_added_company(monkeypatch):
    # Before the add: same criteria, no refresh. This also populates the query cache.
    before_net = _Network(serve_added_board=True)
    monkeypatch.setattr(requests, "get", before_net.get)
    monkeypatch.setattr(requests, "post", before_net.post)
    before = _search()
    assert "Northwind" not in before
    assert before_net.count(ADDED_API) == 0
    yaml_fetches = {url: before_net.count(url) for url in set(before_net.urls)}
    assert len(yaml_fetches) > 100, "the curated catalog must really have been swept"

    # company_add with only the board probe stubbed.
    probe_net = _Network(serve_added_board=True)
    monkeypatch.setattr(requests, "get", probe_net.get)
    added = companies_tools.company_add(ADDED_URL)
    assert "Northwind Labs" in added
    assert user_store.get_company("Northwind Labs")["api_url"] == ADDED_API
    assert [row["api_url"] for row in user_store.list_companies(added_by="session")] == [ADDED_API]

    # After the add: identical criteria, no refresh. The cached query must not hide it.
    after_net = _Network(serve_added_board=True)
    monkeypatch.setattr(requests, "get", after_net.get)
    monkeypatch.setattr(requests, "post", after_net.post)
    after = _search()

    assert after_net.count(ADDED_API) == 1, "the added board was never polled"
    assert "Northwind Labs" in after and "Staff Backend Engineer" in after

    # Feed-cache keys for curated companies are unchanged by the add: nothing
    # that was swept before is fetched again.
    refetched = [url for url in after_net.urls if url in yaml_fetches]
    assert refetched == [], f"{len(refetched)} cached curated feeds were refetched after an add"
    cache = get_cache_store()
    assert cache.peek("discover_ats_feed", ADDED_API) is not None
    assert cache.peek("discover_ats_feed", next(iter(yaml_fetches))) is not None


def _add_northwind() -> None:
    user_store.upsert_company(
        "Northwind Labs",
        provider="greenhouse",
        careers_url=ADDED_URL,
        api_url=ADDED_API,
        tags=["resolved"],
        added_by="session",
    )


def test_service_catalog_and_hashes_after_an_add():
    base_provider = DiscoverRolesService().provider
    assert ADDED_API not in {c.api_url for c in base_provider.catalog.tracked_companies}

    _add_northwind()
    merged = DiscoverRolesService().provider

    assert ADDED_API in {c.api_url for c in merged.catalog.supported_companies()}
    assert merged.query_hash != base_provider.query_hash
    # The shared, cached shipped catalog was not mutated by the merge.
    assert ADDED_API not in {c.api_url for c in load_source_catalog().tracked_companies}
    keys = {
        service._query_cache_key(1, {"q": 1}) for service in (DiscoverRolesService(provider=base_provider), DiscoverRolesService(provider=merged))
    }
    assert len(keys) == 2


def test_discover_status_counts_the_merged_catalog():
    curated = len(load_source_catalog().supported_companies())
    assert f"catalog: {curated} companies (0 added via company_add)" in discover_tools.discover_status()

    _add_northwind()
    assert f"catalog: {curated + 1} companies (1 added via company_add)" in discover_tools.discover_status()


# ---------------------------------------------------------------------------
# board identity: the same board under a different name is one board
# ---------------------------------------------------------------------------


def test_a_name_added_board_that_is_a_curated_board_is_not_polled_twice(monkeypatch):
    curated = next(c for c in load_source_catalog().supported_companies() if c.provider == "greenhouse")
    token = curated.api_url.rstrip("/").split("/")[-2]

    def fake_get(url, headers=None, timeout=None, **kwargs):
        return _json_response({"jobs": [{"id": 1}]} if url == curated.api_url else {}, 200 if url == curated.api_url else 404)

    monkeypatch.setattr(requests, "get", fake_get)
    result = company_resolver.resolve_company(token, added_by="session")
    # Probing a bare name stores the plain board URL, the same string the catalog uses.
    assert result.resolved and result.company["api_url"] == curated.api_url
    user_store.upsert_company(
        "A Different Display Name",
        provider="greenhouse",
        careers_url=result.company["careers_url"],
        api_url=result.company["api_url"],
        tags=[],
        added_by="session",
    )

    merged = DiscoverRolesService().provider.catalog
    polled = [c for c in merged.supported_companies() if c.api_url == curated.api_url]
    assert [c.name for c in polled] == [curated.name]


@pytest.mark.parametrize(
    "url, token",
    [
        ("https://boards.greenhouse.io/acme", "acme"),
        ("https://boards.greenhouse.io/acme/jobs/123", "acme"),
        ("https://boards.eu.greenhouse.io/acme", "acme"),
        ("https://job-boards.greenhouse.io/acme", "acme"),
        ("https://job-boards.eu.greenhouse.io/acme/jobs/9", "acme"),
        ("https://boards.greenhouse.io/embed/job_board?for=acme", "acme"),
    ],
)
def test_detect_api_reads_every_greenhouse_url_shape(url, token):
    from job_search_mcp.services.discovery.ats_provider import detect_api

    company = TrackedCompany("x", True, "", url, "", [], "unknown")
    assert detect_api(company) == {"type": "greenhouse", "url": f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs"}


def test_a_greenhouse_embed_url_never_yields_the_token_embed():
    from job_search_mcp.services.discovery.ats_provider import detect_api

    for url in ("https://boards.greenhouse.io/embed/job_app?token=1", "https://boards.greenhouse.io/embed"):
        company = TrackedCompany("x", True, "", url, "", [], "unknown")
        assert detect_api(company) is None
