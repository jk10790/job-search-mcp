"""Where the server keeps user data. Nothing is ever written inside the package folder."""

from __future__ import annotations

import os
from pathlib import Path

HOME_ENV = "JOB_SEARCH_HOME"
EXPORT_ENV = "JOB_SEARCH_EXPORT_DIR"


def private_dir(path: Path) -> Path:
    """Create `path` (mode 0700) if missing and return it."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def home() -> Path:
    override = os.environ.get(HOME_ENV, "").strip()
    return private_dir(Path(override).expanduser() if override else Path.home() / ".job-search")


def db_path() -> Path:
    return home() / "job-search.db"


def resume_dir() -> Path:
    return private_dir(home() / "resume")


def reports_dir() -> Path:
    return private_dir(home() / "reports")


def export_dir() -> Path:
    override = os.environ.get(EXPORT_ENV, "").strip()
    return Path(override).expanduser() if override else private_dir(home() / "exports")
