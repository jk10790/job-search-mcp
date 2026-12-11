"""Launch the real server over stdio against an empty data dir and use it like a client would."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
RESUME = "Jane Doe\nSenior Backend Engineer\n" + "- Built Python services on AWS\n" * 15


def _text(result) -> str:
    return "".join(block.text for block in result.content)


async def _session_run(home: Path) -> dict:
    env = {**os.environ, "JOB_SEARCH_HOME": str(home)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "job_search_mcp.server"], cwd=str(ROOT), env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            return {
                "tools": {tool.name for tool in tools.tools},
                "status": _text(await session.call_tool("discover_status", {})),
                "saved": _text(await session.call_tool("resume_save", {"text": RESUME})),
                "shown": _text(await session.call_tool("resume_show", {})),
            }


def test_the_server_starts_lists_its_tools_and_serves_a_resume_round_trip(tmp_path):
    home = tmp_path / "home"
    out = asyncio.run(asyncio.wait_for(_session_run(home), timeout=90))

    assert {"discover_status", "discover_search", "resume_save", "resume_show", "fit_prepare", "tailor_start",
            "tailor_draft", "tailor_export", "brief_author", "company_add"} <= out["tools"]
    assert "open_in_app" not in out["tools"]
    assert out["status"].strip()
    assert out["saved"].startswith("Saved resume")
    assert "Senior Backend Engineer" in out["shown"]
    assert (home / "resume" / "resume.txt").exists() and (home / "job-search.db").exists()
