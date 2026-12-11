"""The chat workflow that finishes tailoring: tailor_draft shows the finished draft.

Runs are driven to completion through the real MCP functions (`tailor_start` /
`tailor_record`) with the canned session answers from test_session_flow.py,
over a resume saved with `resume_save`.
"""

from __future__ import annotations

import re

import pytest

from job_search_mcp import paths
from job_search_mcp.pipelines import resumable
from job_search_mcp.services.discover_roles_service import DiscoverRolesService
from job_search_mcp.storage import resume_store, user_store
from job_search_mcp.storage.cache_store import get_cache_store
from tests.test_session_flow import (
    HUMANIZED_RESUME_TEXT,
    JD_TEXT,
    RESUME_TEXT,
    FakeATSProvider,
    _text_for,
)
from job_search_mcp.tools import triage as triage_tools
from job_search_mcp.tools import tailor as tailor_tools
from job_search_mcp.tools import common


# ------------------------------------------------------------------ fixtures


@pytest.fixture(autouse=True)
def _clear_cache():
    get_cache_store().clear_all()
    yield


@pytest.fixture(autouse=True)
def _saved_resume():
    resume_store.save_resume(RESUME_TEXT, "test fixture")


def _user(sub: str) -> int:
    return {"id": user_store.LOCAL_USER_ID}["id"]


_CURRENT = [0]


@pytest.fixture
def me(monkeypatch):
    uid = _user("publish-me")
    _CURRENT[0] = uid
    monkeypatch.setattr(common, "_service",
        lambda: DiscoverRolesService(provider=FakeATSProvider([])),
    )
    return uid


def _role(uid: int, n: int = 1) -> int:
    return user_store.save_or_merge_discovered_role_for_user(
        uid,
        {
            "canonical_url": f"https://boards.example.com/publish/{n}",
            "source_urls": [f"https://boards.example.com/publish/{n}"],
            "source_domain": "boards.example.com",
            "company": "Acme Corp",
            "job_title": "Staff Backend Engineer",
            "raw_text": JD_TEXT,
        },
    )["id"]


def _complete(role_id: int, overrides: dict | None = None) -> str:
    """Drive tailor_start/tailor_record to the end with canned answers; returns the run_id."""
    overrides = overrides or {}
    response = tailor_tools.tailor_start(role_id)
    for _ in range(12):
        if response.startswith("tailor run") and "finished" in response:
            return re.search(r"tailor run (\S+) finished", response).group(1)
        task = re.search(r"task: (\S+)", response).group(1)
        run_id = re.search(r"run_id: (\S+)", response).group(1)
        token = re.search(r"prepare_token: (\S+)", response).group(1)
        answer = overrides.get(task) or overrides.get(task.split(".")[0] + ".*") or _text_for(task)
        response = tailor_tools.tailor_record(run_id, token, answer)
    raise AssertionError(f"did not finish: {response[:300]}")


def _draft_id(draft: str) -> str:
    return re.search(r"draft_id: (\w+)", draft).group(1)


def _app_count() -> int:
    conn = user_store.get_db_connection()
    try:
        return conn.execute("SELECT count(*) FROM applications").fetchone()[0]
    finally:
        conn.close()


# ------------------------------------------------------------------ tailor_draft


def test_draft_shows_the_actual_tailored_text_after_a_real_run(me):
    run_id = _complete(_role(me))
    out = tailor_tools.tailor_draft(run_id)
    assert HUMANIZED_RESUME_TEXT.strip() in out
    assert "Staff Backend Engineer at Acme Corp" in out
    assert "Requirement check (" in out and "validation:" in out and "ATS score" not in out
    assert f"tailor_export(run_id='{run_id}'" in out
    assert "/tailor/run/" not in out
    assert "publish" not in out.lower()


def test_draft_pages_join_to_the_full_text_for_a_long_draft(me, monkeypatch):
    long_text = "\n".join(
        f"- Led workstream {chr(65 + i % 26)}{chr(65 + i // 26 % 26)} building Python services on Kafka and AWS"
        for i in range(400)
    )
    run_id = _complete(_role(me), {"resume.humanize": long_text})
    stored = resumable.get_run(run_id)["context"]["fields"]["tailored_resume"]
    monkeypatch.setattr(tailor_tools, "TOKEN_CAP", 1500)

    pages, offset = [], 0
    while True:
        out = tailor_tools.tailor_draft(run_id, offset=offset)
        body = out.split("---\n", 1)[1].rsplit("\n--- end of page ---", 1)[0]
        pages.append(body)
        more = re.search(r"offset=(\d+)\)", out)
        if "more line(s)" not in out:
            break
        offset = int(more.group(1))
    assert len(pages) > 2
    assert "\n".join(pages) == stored


def test_draft_surfaces_validation_issues_and_unverified_numbers(me):
    run_id = _complete(_role(me))
    row = resumable.get_run(run_id)
    validation = row["context"]["fields"]["validation"]
    validation["is_valid"] = False
    validation["issues"] = [
        {"severity": "error", "category": "content", "message": "Invented employer", "suggestion": "Remove it"},
        {"severity": "warning", "category": "format", "message": "Too long"},
    ]
    validation["metric_provenance"] = {"flagged": ["99.9% uptime"]}
    user_store.update_pipeline_run(run_id, context=row["context"])

    out = tailor_tools.tailor_draft(run_id)
    assert "NOT valid" in out
    assert "ERROR [content] Invented employer" in out and "Remove it" in out
    assert "warning [format] Too long" in out
    assert "UNVERIFIED NUMBERS" in out and "99.9% uptime" in out


def test_draft_refusals(me, monkeypatch):
    assert tailor_tools.tailor_draft("nope").startswith("No tailor run")

    started = tailor_tools.tailor_start(_role(me, 2))
    unfinished = re.search(r"run_id: (\S+)", started).group(1)
    assert "not finished" in tailor_tools.tailor_draft(unfinished)

    preview = tailor_tools.tailor_dry_run(_role(me, 3))
    preview_id = re.search(r"run_id: (\S+)", preview).group(1)
    assert "preview" in tailor_tools.tailor_draft(preview_id)


# ------------------------------------------------------------------ mark_applied helper (for tailor_export)


def _draft_id_for(run_id: str) -> str:
    return tailor_tools._draft_id(resumable.get_run(run_id)["context"]["fields"]["tailored_resume"])


def _context_of(run_id: str):
    _refusal, _row, context = tailor_tools._completed_tailor_run(run_id, "export")
    return context


def test_record_applied_adds_one_tracker_row_and_is_idempotent(me):
    run_id = _complete(_role(me))
    assert _app_count() == 0

    out = tailor_tools._record_applied(run_id, _context_of(run_id))
    assert "Recorded as applied" in out and _app_count() == 1
    conn = user_store.get_db_connection()
    assert conn.execute("SELECT status FROM applications").fetchone()["status"] == "applied"
    conn.close()
    # persisted on the run, so a second call (fresh context) reports instead of duplicating
    assert resumable.get_run(run_id)["context"]["fields"]["application_id"]
    again = tailor_tools._record_applied(run_id, _context_of(run_id))
    assert "already recorded" in again and _app_count() == 1


def test_record_applied_reports_a_tracker_failure_instead_of_raising(me, monkeypatch):
    run_id = _complete(_role(me))

    def boom(*a, **k):
        raise RuntimeError("tracker exploded")

    monkeypatch.setattr(user_store, "record_application", boom)
    out = tailor_tools._record_applied(run_id, _context_of(run_id))
    assert "NOT recorded as applied" in out and "tracker exploded" in out
    assert _app_count() == 0


# ------------------------------------------------------------------ tailor_export


def _db_snapshot():
    conn = user_store.get_db_connection()
    try:
        return {
            t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("applications", "discovered_roles", "pipeline_runs")
        }
    finally:
        conn.close()


def _export_files():
    d = paths.export_dir()
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def test_export_refuses_a_wrong_draft_id_and_writes_nothing(me):
    run_id = _complete(_role(me))
    out = tailor_tools.tailor_export(run_id, "deadbeef0000")
    assert "does not match" in out and "tailor_draft" in out
    assert _export_files() == []


def test_export_refusals_for_unknown_unfinished_and_preview_runs(me):
    assert tailor_tools.tailor_export("nope", "x").startswith("No tailor run")
    unfinished = re.search(r"run_id: (\S+)", tailor_tools.tailor_start(_role(me, 2))).group(1)
    assert "not finished" in tailor_tools.tailor_export(unfinished, "x")
    preview = re.search(r"run_id: (\S+)", tailor_tools.tailor_dry_run(_role(me, 3))).group(1)
    assert "preview" in tailor_tools.tailor_export(preview, "x")
    assert _export_files() == []


@pytest.mark.parametrize("bad", ["", "txt", "docx,txt", "docx,docx", "DOCX;pdf"])
def test_export_rejects_bad_formats(me, bad):
    run_id = _complete(_role(me))
    out = tailor_tools.tailor_export(run_id, _draft_id_for(run_id), formats=bad)
    assert "formats must be" in out and _export_files() == []


def test_export_docx_only_and_both_write_real_files_and_touch_no_db_rows(me):
    import zipfile
    from pathlib import Path

    run_id = _complete(_role(me))
    did = _draft_id_for(run_id)
    before = _db_snapshot()

    out = tailor_tools.tailor_export(run_id, did, formats="docx")
    names = _export_files()
    assert names == ["Acme Corp - Staff Backend Engineer.docx"]
    path = Path(re.search(r"^\s+(/\S.*\.docx)$", out, re.M).group(1))
    assert path.is_absolute() and path.exists()
    assert zipfile.ZipFile(path).testzip() is None
    assert "Not marked as applied" in out

    out = tailor_tools.tailor_export(run_id, did, formats=" PDF , docx ")
    assert len(_export_files()) == 3  # earlier docx kept; new docx gets a suffix, plus the pdf
    pdf = [p for p in re.findall(r"^\s+(/\S.*)$", out, re.M) if p.endswith(".pdf")][0]
    assert Path(pdf).read_bytes().startswith(b"%PDF")
    assert _db_snapshot() == before and _app_count() == 0


def test_export_mark_applied_on_off_and_twice(me):
    run_id = _complete(_role(me))
    did = _draft_id_for(run_id)
    tailor_tools.tailor_export(run_id, did, formats="pdf")
    assert _app_count() == 0
    out = tailor_tools.tailor_export(run_id, did, formats="pdf", mark_applied=True)
    assert "Recorded as applied" in out and _app_count() == 1
    again = tailor_tools.tailor_export(run_id, did, formats="pdf", mark_applied=True)
    assert "already recorded" in again and _app_count() == 1


def test_export_write_failure_is_one_line(me, monkeypatch, tmp_path):
    blocker = tmp_path / "afile"
    blocker.write_text("x")
    monkeypatch.setenv("JOB_SEARCH_EXPORT_DIR", str(blocker / "sub"))
    run_id = _complete(_role(me))
    out = tailor_tools.tailor_export(run_id, _draft_id_for(run_id))
    assert out.startswith("Not exported:") and "\n" not in out and "Traceback" not in out


def test_importing_the_server_does_not_import_the_exporter():
    import subprocess
    import sys

    code = "import sys, job_search_mcp.server; print('job_search_mcp.storage.resume_export' in sys.modules)"
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip().endswith("False"), done.stderr[-400:]


# ------------------------------------------------------------------ runs from before local resumes


def test_old_runs_without_resume_text_say_start_again(me):
    for tool, start in (("fit", None), ("tailor", tailor_tools.tailor_start)):
        role_id = _role(me, 20 if tool == "fit" else 21)
        first = triage_tools.fit_prepare(role_id) if tool == "fit" else start(role_id)
        run_id = re.search(r"run_id: (\S+)", first).group(1)
        token = re.search(r"prepare_token: (\S+)", first).group(1)
        row = resumable.get_run(run_id)
        ctx = row["context"]
        ctx["request"]["resume_text"] = None  # how a pre-change run looks
        ctx["fields"]["resume_text"] = None
        user_store.update_pipeline_run(run_id, context=ctx, completed_steps=[])
        out = (
            triage_tools.fit_record(role_id, run_id, token, "{}")
            if tool == "fit"
            else tailor_tools.tailor_record(run_id, token, "{}")
        )
        assert out.startswith("Not recorded: this run was started before") and "start again" in out and "\n" not in out
