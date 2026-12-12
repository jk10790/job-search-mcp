"""Helpers shared by the tool modules."""

from __future__ import annotations

from typing import Callable, Optional

from .. import report
from ..llm.session_executor import PreparedTask
from ..services.brief_service import BriefService
from ..services.discover_roles_service import DiscoverRolesService
from ..storage import resume_store
from ..storage.user_store import get_db_connection
from ..tool_rendering import TOKEN_CAP, estimate_tokens, sponsorship_summary


def _service() -> DiscoverRolesService:
    return DiscoverRolesService()


def _brief_service() -> BriefService:
    return BriefService()


_NO_RESUME = (
    "No resume saved yet. Call resume_save with one of: file_path=<a .pdf/.docx/.txt/.md file> "
    "or text=<the pasted resume>."
)


def _run_lacks_resume(row: Optional[dict]) -> bool:
    """True for a run started before resumes were saved locally: no resume text on it, and the load step never ran."""
    if not row:
        return False
    context = row.get("context") or {}
    request = context.get("request") or {}
    if not request:  # not a stored pipeline request at all: leave it to the pipeline to complain
        return False
    has_text = request.get("resume_text") or (context.get("fields") or {}).get("resume_text")
    return not has_text and "load_resume" not in (row.get("completed_steps") or [])


def _restart_message(start_tool: str) -> str:
    return (
        f"Not recorded: this run was started before resumes were saved locally and cannot continue; "
        f"start again with {start_tool} (after resume_save)."
    )


def _saved_resume_text() -> Optional[str]:
    """The saved resume's text, or None when there is none (or it cannot be read)."""
    try:
        saved = resume_store.load_resume()
    except OSError:
        return None
    return saved.text if saved else None


def _render_prepared(prepared: PreparedTask) -> str:
    """A `PreparedTask` as text: what a `*_prepare` tool actually hands back.

    The session reads `system`/`human` as its own next input and answers them
    directly -- this is not a summary of the prompt, it IS the prompt, because
    anything less would make the session's answer non-reproducible against
    what a model provider would have been sent.
    """
    return (
        f"task: {prepared.task_id} (tier: {prepared.tier})\n"
        f"prepare_token: {prepared.prepare_token}\n\n"
        f"--- system ---\n{prepared.system}\n\n"
        f"--- human ---\n{prepared.human}"
    )


def _capped_prepared_response(prepared: PreparedTask, batch_size: int, retry_verb: str) -> str:
    """`_render_prepared`, refused instead of returned when it would blow the token cap.

    Exists because `discover.triage`'s per-posting text is not as compact as
    the plan's own design section estimates ("~40 tokens each") -- the actual
    `prepare_triage` implementation carries up to 2000 characters of raw
    posting text per role, ~500 tokens once JSON overhead is counted. A fixed
    batch-size constant chosen from the design doc's estimate would still
    blow the cap in practice, so this measures the real rendered size instead
    of assuming one, and tells the caller a batch size that would actually
    fit -- computed from what THIS batch measured, not guessed.
    """
    rendered = _render_prepared(prepared)
    tokens = estimate_tokens(rendered)
    if tokens <= TOKEN_CAP:
        return rendered
    suggested = max(1, int(batch_size * TOKEN_CAP / tokens * 0.9))
    return (
        f"Refusing to return this: {batch_size} role_ids rendered to ~{tokens} tokens, over the "
        f"~{TOKEN_CAP}-token cap. Returning it anyway would mean either truncating the prompt the "
        f"model is meant to answer (silently dropping roles from the end) or blowing the budget outright "
        f"-- neither is acceptable. {retry_verb} batches of about {suggested} role_ids instead."
    )


def _last_sweep_at(user_id: int) -> Optional[str]:
    """Best-effort "when did this user's inbox last change" -- no dedicated table for it.

    `discovered_roles.last_seen_at` is bumped by every save_or_merge (a fresh
    ATS sweep, or a session `ingest_posting`), so its max across a user's rows
    is a reasonable stand-in for "last sweep" without adding a table. Returns None on any failure (including "no roles yet") rather
    than raising -- `discover_status` must not break because this one extra
    line could not be computed.
    """
    try:
        conn = get_db_connection()
        try:
            row = conn.execute(
                "SELECT MAX(last_seen_at) AS last_seen FROM discovered_roles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return row["last_seen"] if row else None
        finally:
            conn.close()
    except Exception:
        return None


def _sponsorship_line(company_name: object) -> str:
    """The Labor Dept sponsorship line for `company_name`, "" when unknown. Never raises:
    a missing catalog must not fail a fit that is already recorded."""
    try:
        name = str(company_name or "").strip().casefold()
        catalog = getattr(_service().provider, "catalog", None)
        if not name or catalog is None:
            return ""
        company = next((c for c in catalog.tracked_companies if c.name.casefold() == name), None)
        return sponsorship_summary(company, catalog.sponsorship_period)
    except Exception:
        return ""


def with_report(text: str, name: str, build: Callable[[], str]) -> str:
    """`text` plus a last line giving the HTML report `build()` writes as reports/<name>.

    The report is extra: when it cannot be written the tool still succeeds and says why.
    """
    try:
        path = report.write(name, build())
    except Exception as exc:
        return f"{text}\n\nReport not written: {exc}"
    return f"{text}\n\nReport: {path} -- give this path to the user."
