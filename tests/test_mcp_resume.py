"""A locally saved resume feeds fit and tailor.

Everything goes through the real tool functions (`resume_save`, `resume_show`,
`fit_prepare`/`fit_record`, `tailor_start`/`tailor_record`, ...) over a real
(temp) database and a temp resume dir.
"""

from __future__ import annotations

import re

import pytest

from job_search_mcp.pipelines import resumable
from job_search_mcp.services.discover_roles_service import DiscoverRolesService
from job_search_mcp.storage import resume_store, user_store
from job_search_mcp.storage.cache_store import get_cache_store
from tests.test_session_flow import JD_TEXT, RESUME_TEXT, FakeATSProvider, _text_for
from tests.test_resume_store import make_docx, make_pdf, para
from job_search_mcp.tools import discover as discover_tools
from job_search_mcp.tools import triage as triage_tools
from job_search_mcp.tools import resume as resume_tools
from job_search_mcp.tools import tailor as tailor_tools
from job_search_mcp.tools import common

MARKER = "ZQXMARKER-4417"
PAD = "\n" + "Filler experience line.\n" * 10


@pytest.fixture(autouse=True)
def _fresh_cache():
    get_cache_store().clear_all()


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(common, "_service",
        lambda: DiscoverRolesService(provider=FakeATSProvider([])),
    )


def _role(user_id: int, n: int = 1) -> int:
    return user_store.save_or_merge_discovered_role_for_user(
        user_id,
        {
            "canonical_url": f"https://boards.example.com/resume/{n}",
            "source_urls": [f"https://boards.example.com/resume/{n}"],
            "source_domain": "boards.example.com",
            "company": "Acme Corp",
            "job_title": "Staff Backend Engineer",
            "raw_text": JD_TEXT,
        },
    )["id"]


def _field(response: str, name: str) -> str:
    return re.search(rf"{name}: (\S+)", response).group(1)


def _fit_to_the_end(role_id: int, first: str, seen: list[str]) -> str:
    response = first
    for _ in range(8):
        seen.append(response)
        if response.startswith("fit recorded"):
            return response
        response = triage_tools.fit_record(
            role_id, _field(response, "run_id"), _field(response, "prepare_token"), _text_for(_field(response, "task"))
        )
    raise AssertionError(response[:300])


# ------------------------------------------------------------------ resume_save / resume_show


def test_resume_save_from_text_reports_source_size_and_first_lines():
    body = "\n".join(f"line {i}" for i in range(40))
    out = resume_tools.resume_save(text=body, source="my resume page")
    assert "my resume page" in out
    assert f"{len(body)} characters" in out and "40 lines" in out
    assert "line 14" in out and "line 15" not in out and "25 more lines" in out
    assert resume_store.load_resume().text == body


def test_resume_save_requires_exactly_one_of_file_path_and_text(tmp_path):
    f = tmp_path / "r.txt"
    f.write_text("hello")
    assert resume_tools.resume_save() == "Pass exactly one of file_path or text."
    assert resume_tools.resume_save(file_path=str(f), text="x") == "Pass exactly one of file_path or text."
    assert resume_store.load_resume() is None


@pytest.mark.parametrize("kind", ["txt", "md", "docx", "pdf"])
def test_resume_save_reads_each_file_type(tmp_path, kind):
    if kind == "docx":
        f = make_docx(tmp_path / "me.docx", para("Jane Doe") + para("Built it", bullet=True) + para("Filler experience line.") * 10)
    elif kind == "pdf":
        f = make_pdf(tmp_path / "me.pdf", ["Jane Doe", "Built it"] + ["Filler experience line."] * 10)
    else:
        f = tmp_path / f"me.{kind}"
        f.write_text("Jane Doe\n- Built it" + PAD)
    out = resume_tools.resume_save(file_path=str(f))
    assert out.startswith(f"Saved resume from file: me.{kind}") and "Jane Doe" in out
    assert "Built it" in resume_store.load_resume().text


def test_resume_save_errors_are_one_line_and_save_nothing(tmp_path):
    bad = tmp_path / "r.rtf"
    bad.write_text("x")
    for out in (
        resume_tools.resume_save(file_path=str(bad)),
        resume_tools.resume_save(file_path=str(tmp_path / "gone.pdf")),
        resume_tools.resume_save(file_path=str(make_pdf(tmp_path / "scan.pdf", []))),
    ):
        assert out.startswith("Not saved: ") and "\n" not in out
    assert resume_store.load_resume() is None


def test_resume_show_reports_nothing_saved_then_the_text():
    assert "No resume saved" in resume_tools.resume_show() and "resume_save" in resume_tools.resume_show()
    resume_tools.resume_save(text="Jane Doe\nEngineer" + PAD, source="pasted")
    out = resume_tools.resume_show()
    assert "source pasted" in out and "saved 20" in out and "Jane Doe\nEngineer" in out


def test_resume_show_paginates_a_long_resume(monkeypatch):
    lines = [f"- Led workstream {i} building Python services on Kafka and AWS" for i in range(400)]
    resume_tools.resume_save(text="\n".join(lines))
    monkeypatch.setattr(resume_tools, "TOKEN_CAP", 1500)
    got, offset = [], 0
    while True:
        out = resume_tools.resume_show(offset=offset)
        got.append(out.split("---\n", 1)[1].split("\n\n", 1)[0] if "more line(s)" in out else out.split("---\n", 1)[1])
        more = re.search(r"resume_show\(offset=(\d+)\)", out)
        if not more:
            break
        offset = int(more.group(1))
    assert len(got) > 2
    assert "\n".join(got) == "\n".join(lines)
    assert "past the end" in resume_tools.resume_show(offset=10_000)


def test_docstrings_tell_claude_the_two_ways_and_to_resave():
    doc = resume_tools.resume_save.__doc__
    assert "file_path" in doc and "pasted text" in doc and "source" in doc
    assert "call this again" in doc
    assert "resume_save" in resume_tools.resume_show.__doc__
    assert "resume_save" in common._NO_RESUME


def test_the_resume_text_is_never_logged(capsys, caplog, tmp_path, service):
    caplog.set_level(0)
    f = tmp_path / "r.txt"
    f.write_text(f"Jane {MARKER}\nEngineer" + PAD)
    resume_tools.resume_save(file_path=str(f))
    user_id = user_store.LOCAL_USER_ID
    role_id = _role(user_id)
    response = triage_tools.fit_prepare(role_id)
    assert response.startswith("task:") or "task:" in response
    resume_tools.resume_save(text=f"Jane {MARKER} again" + PAD)
    seen = capsys.readouterr()
    assert MARKER not in seen.out + seen.err + caplog.text


# ------------------------------------------------------------------ fit / tailor over the saved text


def test_fit_and_tailor_refuse_without_a_saved_resume_naming_the_way_in(service):
    user_id = user_store.LOCAL_USER_ID
    role_id = _role(user_id)
    for out in (
        triage_tools.fit_prepare(role_id),
        tailor_tools.tailor_start(role_id),
        tailor_tools.tailor_dry_run(role_id),
    ):
        assert "resume_save" in out and "file_path" in out and "text" in out
        assert "\n" not in out


def test_fit_runs_on_the_saved_text(service):
    resume_tools.resume_save(text=RESUME_TEXT)
    user_id = user_store.LOCAL_USER_ID
    role_id = _role(user_id)
    seen: list[str] = []
    final = _fit_to_the_end(role_id, triage_tools.fit_prepare(role_id), seen)
    assert final.startswith("fit recorded")
    run_id = _field(seen[0], "run_id")
    request = resumable.get_run(run_id)["context"]["request"]
    assert request["resume_text"] == resume_store.load_resume().text


def test_the_run_keeps_its_own_resume_when_the_saved_one_changes_mid_run_fit(service):
    resume_tools.resume_save(text=RESUME_TEXT + f"\nOLD {MARKER}")
    old = resume_store.load_resume().text
    user_id = user_store.LOCAL_USER_ID
    role_id = _role(user_id)
    first = triage_tools.fit_prepare(role_id)
    resume_tools.resume_save(text="Somebody Else\nNEWRESUME-9921" + PAD)  # edited mid-run
    seen: list[str] = []
    _fit_to_the_end(role_id, first, seen)
    run = resumable.get_run(_field(first, "run_id"))
    assert run["context"]["request"]["resume_text"] == old
    assert run["context"]["fields"]["resume_text"] == old
    assert not any("NEWRESUME-9921" in r for r in seen)
    assert any(f"OLD {MARKER}" in r for r in seen)  # the old text reached a prompt


def test_the_run_keeps_its_own_resume_when_the_saved_one_changes_mid_run_tailor(service):
    resume_tools.resume_save(text=RESUME_TEXT + f"\nOLD {MARKER}")
    old = resume_store.load_resume().text
    user_id = user_store.LOCAL_USER_ID
    role_id = _role(user_id)
    response = tailor_tools.tailor_start(role_id)
    run_id = _field(response, "run_id")
    resume_tools.resume_save(text="Somebody Else\nNEWRESUME-9921" + PAD)
    for _ in range(12):
        if "finished" in response and response.startswith("tailor run"):
            break
        response = tailor_tools.tailor_record(
            run_id, _field(response, "prepare_token"), _text_for(_field(response, "task"))
        )
    context = resumable.get_run(run_id)["context"]
    assert context["request"]["resume_text"] == old
    assert context["fields"]["resume_text"] == old and context["fields"]["original_resume_text"] == old


def test_tailor_dry_run_uses_the_saved_text_too(service):
    resume_tools.resume_save(text=RESUME_TEXT)
    role_id = _role(user_store.LOCAL_USER_ID)
    out = tailor_tools.tailor_dry_run(role_id)
    run = resumable.get_run(_field(out, "run_id"))
    assert run["context"]["request"]["resume_text"] == resume_store.load_resume().text


def test_fresh_install_works_end_to_end(service):
    status = discover_tools.discover_status()
    assert "user_id: 1" in status
    assert resume_tools.resume_save(text=RESUME_TEXT).startswith("Saved resume")
    role_id = _role(user_store.LOCAL_USER_ID)
    out = triage_tools.fit_prepare(role_id)
    assert "task: resume.parse" in out and "run_id:" in out


def test_resume_save_refuses_a_tiny_text_and_keeps_the_saved_resume():
    resume_tools.resume_save(text=RESUME_TEXT)
    saved = resume_store.load_resume().text
    out = resume_tools.resume_save(text="hi")
    assert out.startswith("Not saved: ") and "200" in out
    assert resume_store.load_resume().text == saved
