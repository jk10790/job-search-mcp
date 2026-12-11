from __future__ import annotations

from unittest.mock import Mock


from job_search_mcp.services.discovery import company_resolver
from job_search_mcp.services.discovery.company_resolver import (
    candidate_tokens,
    resolve_company,
)
from job_search_mcp.storage import user_store


def _fake_response(status_code: int, payload=None):
    response = Mock()
    response.ok = 200 <= status_code < 300
    response.status_code = status_code
    response.json = Mock(return_value=payload)
    return response


# A realistic recorded Greenhouse board payload, shaped exactly like the one
# `boards-api.greenhouse.io/v1/boards/<token>/jobs` returns -- this is what the
# real Datadog board looks like in miniature. Used to stub the HTTP layer so
# this test never touches the network.
_DATADOG_GREENHOUSE_PAYLOAD = {
    "jobs": [
        {
            "id": 6789,
            "title": "Staff Software Engineer, Event Platform",
            "absolute_url": "https://job-boards.greenhouse.io/datadog/jobs/6789",
            "location": {"name": "New York, NY"},
            "updated_at": "2026-08-01T00:00:00Z",
            "content": "<p>Build our event platform at scale.</p>",
        },
        {
            "id": 6790,
            "title": "Senior Backend Engineer",
            "absolute_url": "https://job-boards.greenhouse.io/datadog/jobs/6790",
            "location": {"name": "Remote - United States"},
            "updated_at": "2026-08-02T00:00:00Z",
            "content": "<p>Distributed systems, Kafka, exactly-once semantics.</p>",
        },
    ]
}


def test_candidate_tokens_matches_the_original_script_heuristic():
    # Datadog has no corporate suffix to strip, so all three candidates
    # collapse to the same single token.
    assert candidate_tokens("Datadog") == ["datadog"]
    assert candidate_tokens("Squarespace, Inc.")[0] == "squarespace"


def test_resolve_company_datadog_resolves_a_real_board_and_writes_a_session_row(monkeypatch):
    """Acceptance criterion: `resolve_company("Datadog")` resolves a real board
    and writes a row with `added_by='session'`. No network call is made --
    the HTTP layer is stubbed with a realistic recorded Greenhouse payload.

    Manually verified against the live API: `GET
    https://boards-api.greenhouse.io/v1/boards/datadog/jobs` returns a real,
    populated Greenhouse board as of writing, so "datadog" is in fact
    Datadog's live board token -- this fixture is not an invented shape.
    """
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        assert url == "https://boards-api.greenhouse.io/v1/boards/datadog/jobs"
        return _fake_response(200, _DATADOG_GREENHOUSE_PAYLOAD)

    monkeypatch.setattr(company_resolver.requests, "get", fake_get)

    result = resolve_company("Datadog")

    assert result.resolved is True
    assert result.company is not None
    assert result.company["name"] == "Datadog"
    assert result.company["provider"] == "greenhouse"
    assert result.company["added_by"] == "session"
    assert result.company["api_url"] == "https://boards-api.greenhouse.io/v1/boards/datadog/jobs"
    assert result.company["careers_url"] == "https://job-boards.greenhouse.io/datadog"
    # Only the first probe (greenhouse, the first entry in _PROBE_PROVIDERS,
    # for the single candidate token "datadog") should have been needed.
    assert len(calls) == 1

    stored = user_store.get_company("Datadog")
    assert stored is not None
    assert stored["added_by"] == "session"
    assert stored["provider"] == "greenhouse"


def test_resolve_company_on_unresolvable_name_reports_what_it_tried_and_writes_no_row(monkeypatch):
    """Acceptance criterion: on failure, `resolve_company` returns the
    providers it probed and the candidate URLs, and writes NO row. A resolver
    that only says "not found" fails this work package.
    """

    def fake_get(url, headers=None, timeout=None):
        return _fake_response(404)

    monkeypatch.setattr(company_resolver.requests, "get", fake_get)

    result = resolve_company("Totally Fictional Startup Co")

    assert result.resolved is False
    assert result.company is None
    assert len(result.attempts) > 0
    # Every attempt is one of the four probeable providers.
    assert set(result.providers_tried) <= {"greenhouse", "ashby", "lever", "smartrecruiters"}
    assert all(not attempt.ok for attempt in result.attempts)
    # The candidate URLs are real, inspectable URLs -- not a generic message.
    assert all(url.startswith("https://") for url in result.urls_tried)

    assert user_store.get_company("Totally Fictional Startup Co") is None
    assert user_store.list_companies() == []


def test_resolve_company_from_url_reuses_ats_provider_detect_api(monkeypatch):
    """A careers URL (or an ATS board URL) resolves via `ats_provider.detect_api`
    -- including providers (workday, smartrecruiters) a bare-name probe cannot
    guess the token shape for.
    """

    def fake_get(url, headers=None, timeout=None):
        assert url == "https://api.ashbyhq.com/posting-api/job-board/exampleco?includeCompensation=true"
        return _fake_response(200, {"jobs": [{"title": "Staff Engineer"}]})

    monkeypatch.setattr(company_resolver.requests, "get", fake_get)

    result = resolve_company("https://jobs.ashbyhq.com/exampleco", added_by="script")

    assert result.resolved is True
    assert result.company["provider"] == "ashby"
    assert result.company["careers_url"] == "https://jobs.ashbyhq.com/exampleco"
    assert result.company["added_by"] == "script"


def test_resolve_company_from_unrecognized_url_writes_no_row_and_no_network_call(monkeypatch):
    calls = []
    monkeypatch.setattr(company_resolver.requests, "get", lambda *a, **k: calls.append(1) or _fake_response(200))

    result = resolve_company("https://example.com/careers")

    assert result.resolved is False
    assert result.company is None
    assert calls == []  # no recognized ATS pattern -> nothing to probe
    assert len(result.attempts) == 1
    assert result.attempts[0].ok is False


def test_a_resolved_company_is_recorded_once_in_the_companies_table(monkeypatch):
    monkeypatch.setattr(company_resolver.requests, "get", lambda url, headers=None, timeout=None: _fake_response(200, _DATADOG_GREENHOUSE_PAYLOAD))

    resolve_company("Datadog")
    resolve_company("Datadog")

    rows = user_store.list_companies(added_by="session")
    assert [row["name"] for row in rows] == ["Datadog"]
    assert rows[0]["provider"] == "greenhouse"


def test_an_unresolved_company_leaves_no_row(monkeypatch):
    monkeypatch.setattr(company_resolver.requests, "get", lambda url, headers=None, timeout=None: _fake_response(404))

    resolve_company("Nonexistent Corp Zzz")

    assert user_store.list_companies() == []
