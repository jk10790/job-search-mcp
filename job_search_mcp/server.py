"""Stdio MCP server `job-search`: `python -m job_search_mcp.server`."""

from __future__ import annotations

from .tools import brief, companies, discover, resume, tailor, triage  # noqa: F401  (registers the tools)
from .tools.app import mcp


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
