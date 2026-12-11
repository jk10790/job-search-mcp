"""All user data lives in one private data dir; the package folder is never written to."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import job_search_mcp
from job_search_mcp import paths
from job_search_mcp.services.discovery import company_resolver
from job_search_mcp.storage import resume_store, user_store
from tests.test_company_resolver import _DATADOG_GREENHOUSE_PAYLOAD, _fake_response

PACKAGE = Path(job_search_mcp.__file__).parent


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _package_files() -> dict:
    return {
        str(p): p.stat().st_mtime_ns
        for p in PACKAGE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


def test_the_home_defaults_to_a_private_folder_under_the_users_home(monkeypatch, tmp_path):
    monkeypatch.delenv("JOB_SEARCH_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert paths.home() == tmp_path / ".job-search"
    assert _mode(paths.home()) == 0o700


def test_job_search_home_moves_everything(monkeypatch, tmp_path):
    target = tmp_path / "elsewhere"
    monkeypatch.setenv("JOB_SEARCH_HOME", str(target))
    resume_store.save_resume("Jane Doe\nEngineer\n" + "Filler experience line.\n" * 12, "pasted")
    user_store.get_db_connection().close()
    assert (target / "job-search.db").exists()
    assert (target / "resume" / "resume.txt").exists()


def test_the_database_and_the_saved_resume_are_owner_only():
    resume_store.save_resume("Jane Doe\nEngineer\n" + "Filler experience line.\n" * 12, "pasted")
    user_store.get_db_connection().close()
    for directory in (paths.home(), paths.resume_dir()):
        assert _mode(directory) == 0o700
    for file in (paths.db_path(), *paths.resume_dir().iterdir()):
        assert _mode(file) == 0o600


def test_a_loosely_permissioned_home_is_tightened(monkeypatch, tmp_path):
    loose = tmp_path / "loose"
    loose.mkdir()
    os.chmod(loose, 0o755)
    monkeypatch.setenv("JOB_SEARCH_HOME", str(loose))
    paths.home()
    assert _mode(loose) == 0o700


def test_exports_default_to_the_home_and_follow_the_override(monkeypatch, tmp_path):
    assert paths.export_dir() == paths.home() / "exports"
    assert _mode(paths.export_dir()) == 0o700
    monkeypatch.setenv("JOB_SEARCH_EXPORT_DIR", str(tmp_path / "out"))
    assert paths.export_dir() == tmp_path / "out"


def test_adding_a_company_and_saving_data_write_nothing_into_the_package(monkeypatch):
    before = _package_files()
    monkeypatch.setattr(
        company_resolver.requests, "get",
        lambda url, headers=None, timeout=None: _fake_response(200, _DATADOG_GREENHOUSE_PAYLOAD),
    )
    company_resolver.resolve_company("Datadog")
    resume_store.save_resume("Jane Doe\nEngineer\n" + "Filler experience line.\n" * 12, "pasted")
    user_store.get_db_connection().close()

    assert user_store.get_company("Datadog")
    assert _package_files() == before
