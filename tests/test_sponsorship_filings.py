"""Per-company H-1B / PERM filing counts: loading, the summary line, and where it is shown."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from job_search_mcp.tool_rendering import sponsorship_summary
from job_search_mcp.services.discovery.source_catalog import (
    SourceCatalogError,
    TrackedCompany,
    load_source_catalog,
)
from job_search_mcp.tools import discover as discover_tools
from job_search_mcp.tools import triage as triage_tools
from job_search_mcp.tools import common

PERIOD = "Oct 2025 - Sep 2026"


def _company(name="Acme", policy="yes", h1b=None, perm=None) -> TrackedCompany:
    return TrackedCompany(
        name=name, enabled=True, provider="greenhouse", careers_url="u", api_url="a", tags=[],
        sponsorship_policy=policy, h1b_filings=h1b, perm_filings=perm,
    )


# -- loading ----------------------------------------------------------------

def _write_catalog(tmp_path, **extra):
    company = {
        "name": "Acme", "provider": "greenhouse", "careers_url": "https://x/acme",
        "api_url": "https://x/api/acme", "sponsorship_policy": "yes", **extra.pop("company", {}),
    }
    payload = {
        "version": 1,
        "title_guardrails": {"positive": ["engineer"], "negative": [], "seniority_boost": []},
        "tracked_companies": [company],
        **extra,
    }
    path = tmp_path / "catalog.yml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return str(path)


def test_catalog_parses_counts_and_period(tmp_path):
    catalog = load_source_catalog(
        _write_catalog(tmp_path, sponsorship_period=PERIOD, company={"h1b_filings": 12, "perm_filings": 0})
    )
    assert catalog.sponsorship_period == PERIOD
    assert (catalog.tracked_companies[0].h1b_filings, catalog.tracked_companies[0].perm_filings) == (12, 0)


def test_catalog_counts_default_to_none(tmp_path):
    catalog = load_source_catalog(_write_catalog(tmp_path))
    assert catalog.sponsorship_period == ""
    assert catalog.tracked_companies[0].h1b_filings is None


@pytest.mark.parametrize("bad", [-1, "many", 2.5, True])
def test_catalog_rejects_invalid_counts(tmp_path, bad):
    with pytest.raises(SourceCatalogError):
        load_source_catalog(_write_catalog(tmp_path, company={"h1b_filings": bad}))


# -- summary ----------------------------------------------------------------

@pytest.mark.parametrize("h1b, perm", [(237, 0), (40, 2), (0, 0), (2, 1)])
def test_summary_states_the_counts_and_no_verdict(h1b, perm):
    line = sponsorship_summary(_company(h1b=h1b, perm=perm), PERIOD)
    assert line == (
        f"sponsorship (US Labor Dept, {PERIOD}): {h1b} H-1B filings, {perm} green card (PERM) certifications."
    )


def test_summary_without_counts():
    assert sponsorship_summary(_company(policy="unknown"), PERIOD) == (
        "sponsorship: no Labor Dept filings matched; ask the employer."
    )
    assert sponsorship_summary(_company(policy="yes"), PERIOD) == (
        "sponsorship: marked as a sponsor, but no recent Labor Dept filings matched; ask the employer."
    )


def test_summary_omitted_for_uncatalogued_company():
    assert sponsorship_summary(None, PERIOD) == ""


# -- wiring -----------------------------------------------------------------

def _provider(*companies):
    catalog = SimpleNamespace(tracked_companies=list(companies), sponsorship_period=PERIOD)
    return SimpleNamespace(catalog=catalog)


class _Service:
    def __init__(self, provider, company="Acme"):
        self.provider = provider
        self._company = company

    def get_role_detail(self, user_id, role_id):
        return {"id": role_id, "company": self._company, "job_title": "Engineer", "raw_text": "jd"}

    def continue_role_fit(self, *args, **kwargs):
        return {
            "role": {"id": 7, "company": self._company},
            "evaluation": {"score": 8, "should_apply": True, "matching_areas": [], "missing_areas": []},
        }


@pytest.fixture
def wired(monkeypatch):
    def _install(service):
        monkeypatch.setattr(common, "_service", lambda: service)
        monkeypatch.setattr(common, "_saved_resume_text", lambda: "Jane Doe resume")
        monkeypatch.setattr(discover_tools, "compute_freshness_for_roles", lambda roles: {})

    return _install


EXPECTED = "sponsorship (US Labor Dept, Oct 2025 - Sep 2026): 237 H-1B filings, 0 green card"


def test_fit_record_shows_sponsorship_line(wired):
    wired(_Service(_provider(_company("acme", h1b=237, perm=0))))  # casefold match
    out = triage_tools.fit_record(7, "run", "tok", "{}")
    assert out.startswith("fit recorded for [7]: 8/10")
    assert EXPECTED in out


def test_discover_role_shows_sponsorship_line(wired):
    wired(_Service(_provider(_company("Acme", h1b=237, perm=0))))
    assert EXPECTED in discover_tools.discover_role(7)


def test_company_missing_from_catalog_is_omitted(wired):
    wired(_Service(_provider(_company("Other", h1b=5, perm=5))))
    assert "sponsorship" not in triage_tools.fit_record(7, "run", "tok", "{}")
    assert "sponsorship" not in discover_tools.discover_role(7)


def test_lookup_failure_never_fails_a_recorded_fit(wired):
    wired(_Service(SimpleNamespace()))  # provider without a catalog
    assert "fit recorded for [7]" in triage_tools.fit_record(7, "run", "tok", "{}")
    wired(_Service(SimpleNamespace(catalog=object())))  # catalog that blows up on lookup
    assert "fit recorded for [7]" in triage_tools.fit_record(7, "run", "tok", "{}")


# -- build_sponsors --apply -------------------------------------------------
