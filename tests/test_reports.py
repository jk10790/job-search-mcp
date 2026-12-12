"""The HTML reports the tools write: safe to open, complete, and a failure never breaks a tool."""

from __future__ import annotations

import functools
import html
import re
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from job_search_mcp import paths, report
from job_search_mcp.tools import common
from job_search_mcp.tools import discover as discover_tools
from job_search_mcp.tools import triage as triage_tools
from job_search_mcp.tools import tailor as tailor_tools
from tests.test_session_flow import HUMANIZED_RESUME_TEXT, RESUME_TEXT, FakeATSProvider, _text_for
from tests.test_tailor_draft import _clear_cache, _complete, _role, _saved_resume, me  # noqa: F401


def _roles(n: int) -> list[dict]:
    return [
        {"id": i, "company": f"Company{i}", "job_title": f"Engineer {i}", "location": "Remote", "remote_mode": "remote",
         "canonical_url": f"https://jobs.example.com/{i}", "fit_score": 7, "possible_blockers": ["visa"]}
        for i in range(1, n + 1)
    ]


@pytest.fixture
def stub_service(monkeypatch):
    roles = _roles(3)
    service = SimpleNamespace(
        search_roles=lambda *a, **k: {"roles": roles, "warnings": ["Dropped 2 by your brief: 2 for no hybrid"], "result_source": "live"},
        list_roles=lambda *a, **k: roles,
    )
    monkeypatch.setattr(common, "_service", lambda: service)
    return roles


def _report_path(output: str) -> Path:
    lines = output.rstrip().splitlines()
    assert lines[-1].startswith("Report: ") and lines[-1].endswith(" -- give this path to the user.")
    return Path(lines[-1][len("Report: "):-len(" -- give this path to the user.")])


def _fit(role_id: int) -> str:
    response = triage_tools.fit_prepare(role_id)
    for _ in range(6):
        if "fit recorded for" in response:
            return response
        task = re.search(r"task: (\S+)", response).group(1)
        run = re.search(r"run_id: (\S+)", response).group(1)
        token = re.search(r"prepare_token: (\S+)", response).group(1)
        response = triage_tools.fit_record(role_id, run, token, _text_for(task))
    raise AssertionError(response[:300])


# ------------------------------------------------------------------ safety


def test_posting_text_and_links_render_inert():
    role = {
        "id": 1, "company": "<b>Evil</b>", "job_title": "<script>alert(1)</script>",
        "raw_text": "<script>alert(2)</script> <img src=x onerror=alert(3)>",
        "apply_url": "javascript:alert(4)", "canonical_url": "https://jobs.example.com/1",
    }
    evaluation = {"score": 5, "should_apply": True, "matching_areas": ["<i>x</i>"], "missing_areas": []}
    pages = [
        report.fit_report(role, evaluation, "<u>sponsor</u>"),
        report.search_report([role], "Search", ["<s>fact</s>"], ["<script>warn</script>"]),
    ]
    for page in pages:
        assert "<script" not in page and "<img" not in page and "<b>" not in page and "<i>" not in page
        assert 'href="javascript' not in page.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in pages[0]
    assert "javascript:alert(4)" in pages[0]  # shown as text, not linked
    linked = report.search_report([{"id": 2, "canonical_url": "https://jobs.example.com/2"}], "Search", [])
    assert 'href="https://jobs.example.com/2" rel="noopener noreferrer"' in linked
    assert "default-src 'none'" in pages[0]


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/html,x", "ftp://x.example.com/a", "//x.example.com", "not a url"])
def test_only_http_links_are_linked(url):
    assert "<a " not in report._link(url)
    assert html.escape(url) in report._link(url)


# ------------------------------------------------------------------ writing


def test_report_is_written_0600_under_the_home_and_replaced_atomically():
    first = report.write("search.html", "<p>one</p>")
    assert first == (paths.home() / "reports" / "search.html").resolve()
    assert stat.S_IMODE(first.stat().st_mode) == 0o600
    assert stat.S_IMODE(first.parent.stat().st_mode) == 0o700

    report.write("search.html", "<p>two</p>")
    assert first.read_text() == "<p>two</p>"
    assert [p.name for p in first.parent.iterdir()] == ["search.html"]


def test_failed_write_leaves_no_partial_file(monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(report.os, "replace", boom)
    with pytest.raises(OSError):
        report.write("search.html", "<p>x</p>")
    assert list(paths.reports_dir().iterdir()) == []


# ------------------------------------------------------------------ tool outputs


def test_search_and_list_end_with_the_report_path(stub_service):
    for out in (discover_tools.discover_search(search_intent="x"), discover_tools.discover_list()):
        path = _report_path(out)
        assert path == (paths.reports_dir() / "search.html").resolve()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    page = path.read_text()
    assert "Company3" in page and "Dropped 2 by your brief" not in page  # list: no warnings
    discover_tools.discover_search(search_intent="x")
    assert "Dropped 2 by your brief: 2 for no hybrid" in path.read_text()


def test_search_report_holds_every_role_even_when_the_text_is_paged(monkeypatch, stub_service):
    many = _roles(60)
    stub_service[:] = many
    monkeypatch.setattr(discover_tools, "render_role_list", functools.partial(discover_tools.render_role_list, max_tokens=500))
    out = discover_tools.discover_search(search_intent="x")
    assert "not shown" in out and "Company60" not in out
    page = _report_path(out).read_text()
    assert all(f"Company{i}<" in page for i in range(1, 61))


def test_a_failed_report_never_fails_the_tool(monkeypatch, stub_service):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(report, "write", boom)
    out = discover_tools.discover_list()
    assert "Company1" in out and out.endswith("Report not written: disk full")


def test_fit_record_ends_with_the_report_path_and_the_report_has_the_facts(monkeypatch):
    from job_search_mcp.services.discover_roles_service import DiscoverRolesService
    from job_search_mcp.storage import user_store
    from tests.test_session_flow import JD_TEXT

    role = user_store.save_or_merge_discovered_role_for_user(
        user_store.LOCAL_USER_ID,
        {"canonical_url": "https://boards.example.com/r/1", "source_urls": ["https://boards.example.com/r/1"],
         "source_domain": "boards.example.com", "company": "Acme Corp", "job_title": "Staff Backend Engineer",
         "raw_text": JD_TEXT},
    )
    monkeypatch.setattr(common, "_service", lambda: DiscoverRolesService(provider=FakeATSProvider([])))

    out = _fit(role["id"])
    path = _report_path(out)
    assert path.name == f"fit-{role['id']}.html"
    page = path.read_text()
    assert "Fit: Staff Backend Engineer at Acme Corp" in page
    assert re.search(r"fit recorded for \[\d+\]: (\S+)/10, should_apply=(\w+)", out).group(1) + "/10" in page
    checks = user_store.get_discovered_role_for_user(user_store.LOCAL_USER_ID, role["id"])["fit_evaluation"]["requirement_report"]["checks"]
    assert checks
    for row in checks:
        assert html.escape(row["quote"]) in page
        assert all(html.escape(q) in page for q in row["resume_quotes"])


def test_draft_report_lists_what_changed_and_the_path_is_given(me):
    run_id = _complete(_role(me))
    out = tailor_tools.tailor_draft(run_id)
    path = _report_path(out)
    assert path.name.startswith("draft-") and path.name == f"draft-{re.search(r'draft_id: (\w+)', out).group(1)}.html"
    page = path.read_text()
    added = [l for l in HUMANIZED_RESUME_TEXT.splitlines() if l.strip() and l not in RESUME_TEXT.splitlines()]
    assert added, "fixture drafts should differ from the saved resume"
    assert re.search(rf'<tr class="add"><td>added</td><td>\+</td><td><pre>{re.escape(html.escape(added[0]))}</pre>', page)
    assert "What changed" in page and "Full draft" in page and "Requirement check" in page
