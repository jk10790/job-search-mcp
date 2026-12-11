"""SQLite store for roles, briefs, companies, evidence and resumable pipeline runs."""

from __future__ import annotations

import json
import os
import sqlite3
from hashlib import sha256
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from .. import paths
from ..utils.posting_age import relative_posted_label

LOCAL_USER_ID = 1


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value or [])


def _json_loads(value: Optional[str], fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback


def get_db_connection() -> sqlite3.Connection:
    path = paths.db_path()
    created = not path.exists()
    conn = sqlite3.connect(path)
    if created:
        os.chmod(path, 0o600)
    conn.row_factory = sqlite3.Row
    _initialize_schema(conn)
    return conn


def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS discovered_roles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            canonical_url TEXT NOT NULL,
            source_domain TEXT NOT NULL,
            company TEXT NOT NULL,
            job_title TEXT NOT NULL,
            matched_title_variant TEXT,
            location TEXT,
            remote_mode TEXT NOT NULL DEFAULT 'unknown',
            apply_url TEXT,
            posted_at TEXT,
            posted_label TEXT,
            archetype TEXT NOT NULL DEFAULT 'unknown',
            extraction_confidence REAL NOT NULL DEFAULT 0.0,
            raw_text TEXT NOT NULL DEFAULT '',
            raw_text_hash TEXT,
            short_tldr TEXT NOT NULL DEFAULT '',
            matched_filters_json TEXT NOT NULL DEFAULT '[]',
            possible_blockers_json TEXT NOT NULL DEFAULT '[]',
            compensation TEXT,
            fit_score REAL,
            fit_should_apply INTEGER,
            fit_evaluation_json TEXT,
            fit_evaluated_at TEXT,
            rank_score REAL NOT NULL DEFAULT 0.0,
            triage_verdict TEXT,
            triage_reason TEXT,
            triage_quote TEXT,
            brief_version INTEGER,
            freshness_json TEXT,
            inbox_state TEXT NOT NULL DEFAULT 'discovered',
            opened_in_tailor_at TEXT,
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(user_id, canonical_url)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS discovered_role_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            discovered_role_id INTEGER NOT NULL,
            decision TEXT NOT NULL,
            reasons_json TEXT NOT NULL DEFAULT '[]',
            comment TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(discovered_role_id) REFERENCES discovered_roles(id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS briefs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            version INTEGER NOT NULL,
            body_yaml TEXT NOT NULL,
            derived_criteria_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            accepted_at TEXT,
            UNIQUE(user_id, version)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS brief_edit_proposals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            brief_id INTEGER NOT NULL,
            diff_yaml TEXT NOT NULL,
            rationale TEXT NOT NULL,
            evidence_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'proposed',
            created_at TEXT NOT NULL,
            decided_at TEXT,
            FOREIGN KEY(brief_id) REFERENCES briefs(id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS companies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            enabled INTEGER NOT NULL DEFAULT 1,
            provider TEXT,
            careers_url TEXT,
            api_url TEXT,
            tags_json TEXT NOT NULL DEFAULT '[]',
            sponsorship_policy TEXT NOT NULL DEFAULT 'unknown',
            added_by TEXT NOT NULL DEFAULT 'catalog',
            added_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS company_evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            kind TEXT NOT NULL DEFAULT 'stated',
            source_url TEXT NOT NULL,
            quote TEXT,
            confidence REAL NOT NULL DEFAULT 0.0,
            captured_at TEXT NOT NULL,
            FOREIGN KEY(company_id) REFERENCES companies(id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS role_sightings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role_id INTEGER NOT NULL,
            seen_at TEXT NOT NULL,
            source TEXT NOT NULL,
            body_hash TEXT,
            req_id TEXT,
            FOREIGN KEY(role_id) REFERENCES discovered_roles(id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL UNIQUE,
            user_id INTEGER,
            pipeline TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'awaiting_completion',
            context_json TEXT NOT NULL,
            completed_steps_json TEXT NOT NULL DEFAULT '[]',
            tape_json TEXT NOT NULL DEFAULT '[]',
            pending_task_json TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cache_entries (
            namespace TEXT NOT NULL,
            cache_key TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_used_at TEXT NOT NULL,
            expires_at TEXT,
            PRIMARY KEY (namespace, cache_key)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            job_title TEXT NOT NULL,
            company TEXT NOT NULL,
            job_url TEXT,
            application_date TEXT NOT NULL,
            status TEXT DEFAULT 'applied',
            fit_score INTEGER,
            notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_discovered_roles_user_state ON discovered_roles(user_id, inbox_state)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_discovered_roles_user_rank ON discovered_roles(user_id, rank_score DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_discovered_roles_user_seen ON discovered_roles(user_id, last_seen_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_discovered_roles_user_posted ON discovered_roles(user_id, posted_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_discovered_roles_hash ON discovered_roles(raw_text_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_discovered_feedback_user_role ON discovered_role_feedback(user_id, discovered_role_id, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_briefs_user_version ON briefs(user_id, version DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_brief_edit_proposals_user_status ON brief_edit_proposals(user_id, status, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_brief_edit_proposals_brief ON brief_edit_proposals(brief_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_company_evidence_company_question ON company_evidence(company_id, question)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_role_sightings_role ON role_sightings(role_id, seen_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_namespace ON cache_entries(namespace)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_expires_at ON cache_entries(expires_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pipeline_runs_user ON pipeline_runs(user_id, status)")
    conn.commit()


DISCOVERED_ROLE_INBOX_STATES = {"discovered", "shortlisted", "dismissed"}
DISCOVERED_ROLE_SORTS = {"default", "fit"}


# Columns the inbox list view needs. raw_text is deliberately excluded: it holds the
# whole posting body, and shipping it for every row makes a list response that renders
# only short_tldr many megabytes wide. The detail endpoint serves the body instead.
DISCOVERED_ROLE_LIST_COLUMNS = (
    "id, user_id, canonical_url, source_domain, company, job_title, "
    "matched_title_variant, location, remote_mode, apply_url, posted_at, "
    "posted_label, archetype, extraction_confidence, raw_text_hash, "
    "short_tldr, matched_filters_json, possible_blockers_json, compensation, fit_score, "
    "fit_should_apply, fit_evaluated_at, rank_score, triage_verdict, triage_reason, "
    "inbox_state, opened_in_tailor_at, "
    "first_seen_at, last_seen_at, "
    "created_at, updated_at"
)


def _normalize_discovered_role_row(row: sqlite3.Row) -> Dict[str, Any]:
    payload = dict(row)
    payload["matched_filters"] = _json_loads(payload.pop("matched_filters_json", "[]"), [])
    payload["possible_blockers"] = _json_loads(payload.pop("possible_blockers_json", "[]"), [])
    if "fit_evaluation_json" in payload:
        payload["fit_evaluation"] = _json_loads(payload.pop("fit_evaluation_json") or "null", None)
    if payload.get("fit_should_apply") is not None:
        payload["fit_should_apply"] = bool(payload["fit_should_apply"])
    # The stored label is the age at save time and goes stale; recompute it from
    # posted_at on every read. It remains only as the fallback for rows with no
    # parseable posted_at.
    payload["posted_label"] = relative_posted_label(payload.get("posted_at")) or payload.get("posted_label")
    return payload


def _normalize_discovered_feedback_row(row: sqlite3.Row) -> Dict[str, Any]:
    payload = dict(row)
    payload["reasons"] = _json_loads(payload.pop("reasons_json", "[]"), [])
    return payload


def save_or_merge_discovered_role_for_user(user_id: int, role_payload: Dict[str, Any]) -> Dict[str, Any]:
    now = _utcnow()
    canonical_url = str(role_payload.get("canonical_url") or "").strip()
    if not canonical_url:
        raise ValueError("canonical_url is required")

    raw_text = str(role_payload.get("raw_text") or "")
    raw_text_hash = role_payload.get("raw_text_hash") or (sha256(raw_text.encode("utf-8")).hexdigest() if raw_text else None)

    conn = get_db_connection()
    try:
        existing = conn.execute(
            """
            SELECT id, inbox_state, opened_in_tailor_at
            FROM discovered_roles
            WHERE user_id = ? AND canonical_url = ?
            """,
            (user_id, canonical_url),
        ).fetchone()

        if existing:
            conn.execute(
                """
                UPDATE discovered_roles
                SET source_domain = ?, company = ?, job_title = ?, matched_title_variant = ?,
                    location = ?, remote_mode = ?, apply_url = ?, posted_at = ?, posted_label = ?,
                    archetype = ?, extraction_confidence = ?, raw_text = ?, raw_text_hash = ?,
                    short_tldr = ?, matched_filters_json = ?, possible_blockers_json = ?, rank_score = ?,
                    compensation = ?,
                    last_seen_at = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    str(role_payload.get("source_domain") or ""),
                    str(role_payload.get("company") or ""),
                    str(role_payload.get("job_title") or ""),
                    role_payload.get("matched_title_variant"),
                    role_payload.get("location"),
                    str(role_payload.get("remote_mode") or "unknown"),
                    role_payload.get("apply_url"),
                    role_payload.get("posted_at"),
                    role_payload.get("posted_label"),
                    str(role_payload.get("archetype") or "unknown"),
                    float(role_payload.get("extraction_confidence") or 0.0),
                    raw_text,
                    raw_text_hash,
                    str(role_payload.get("short_tldr") or ""),
                    _json_dumps(role_payload.get("matched_filters") or []),
                    _json_dumps(role_payload.get("possible_blockers") or []),
                    float(role_payload.get("rank_score") or 0.0),
                    role_payload.get("compensation"),
                    now,
                    now,
                    existing["id"],
                    user_id,
                ),
            )
            role_id = existing["id"]
        else:
            cursor = conn.execute(
                """
                INSERT INTO discovered_roles (
                    user_id, canonical_url, source_domain, company, job_title, matched_title_variant,
                    location, remote_mode, apply_url, posted_at, posted_label,
                    archetype, extraction_confidence, raw_text, raw_text_hash, short_tldr, matched_filters_json,
                    possible_blockers_json, rank_score, compensation, inbox_state, opened_in_tailor_at,
                    first_seen_at, last_seen_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'discovered', NULL, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    canonical_url,
                    str(role_payload.get("source_domain") or ""),
                    str(role_payload.get("company") or ""),
                    str(role_payload.get("job_title") or ""),
                    role_payload.get("matched_title_variant"),
                    role_payload.get("location"),
                    str(role_payload.get("remote_mode") or "unknown"),
                    role_payload.get("apply_url"),
                    role_payload.get("posted_at"),
                    role_payload.get("posted_label"),
                    str(role_payload.get("archetype") or "unknown"),
                    float(role_payload.get("extraction_confidence") or 0.0),
                    raw_text,
                    raw_text_hash,
                    str(role_payload.get("short_tldr") or ""),
                    _json_dumps(role_payload.get("matched_filters") or []),
                    _json_dumps(role_payload.get("possible_blockers") or []),
                    float(role_payload.get("rank_score") or 0.0),
                    role_payload.get("compensation"),
                    now,
                    now,
                    now,
                    now,
                ),
            )
            role_id = cursor.lastrowid

        conn.commit()
        row = conn.execute("SELECT * FROM discovered_roles WHERE user_id = ? AND id = ?", (user_id, role_id)).fetchone()
        return _normalize_discovered_role_row(row) if row else {}
    finally:
        conn.close()


def get_discovered_role_for_user(user_id: int, role_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM discovered_roles WHERE user_id = ? AND id = ?",
            (user_id, role_id),
        ).fetchone()
        return _normalize_discovered_role_row(row) if row else None
    finally:
        conn.close()


def list_discovered_roles_for_user(
    user_id: int,
    inbox_state: str = "active",
    search: Optional[str] = None,
    limit: int = 50,
    sort: str = "default",
    evaluated_only: bool = False,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """List a user's discovered roles, newest/highest-ranked first within `inbox_state`.

    `offset` (default 0, so every pre-existing caller that never passed it is
    unaffected) skips this many matching rows before `limit` is applied, via a
    real SQL `OFFSET` -- this is what lets a caller reach the 101st+ row of a
    large inbox; previously this function had no way to express that at all
    (a bare `LIMIT` with no offset), so `discover_list` could never page past
    the top 100 rows no matter what it passed for `offset` upstream. See
    `job_search_mcp.agent.mcp_discovery.discover_list` for the caller that
    threads a session's `offset` argument through to this parameter.
    """
    limit = max(1, min(int(limit or 50), 100))
    offset = max(0, int(offset or 0))
    normalized_state = (inbox_state or "active").strip().lower()
    normalized_sort = (sort or "default").strip().lower()
    if normalized_sort not in DISCOVERED_ROLE_SORTS:
        raise ValueError("Unsupported sort")
    clauses = ["user_id = ?"]
    params: List[Any] = [user_id]

    if normalized_state == "active":
        clauses.append("inbox_state IN ('discovered', 'shortlisted')")
        order_by = "CASE WHEN inbox_state = 'shortlisted' THEN 0 ELSE 1 END, rank_score DESC, posted_at DESC, last_seen_at DESC"
    elif normalized_state == "all":
        order_by = "CASE WHEN inbox_state = 'shortlisted' THEN 0 WHEN inbox_state = 'discovered' THEN 1 ELSE 2 END, rank_score DESC, posted_at DESC, last_seen_at DESC"
    elif normalized_state == "dismissed":
        clauses.append("inbox_state = 'dismissed'")
        order_by = """
            (
                SELECT MAX(created_at)
                FROM discovered_role_feedback feedback
                WHERE feedback.user_id = discovered_roles.user_id
                  AND feedback.discovered_role_id = discovered_roles.id
            ) DESC,
            updated_at DESC
        """
    elif normalized_state in {"discovered", "shortlisted"}:
        clauses.append("inbox_state = ?")
        params.append(normalized_state)
        order_by = "rank_score DESC, posted_at DESC, last_seen_at DESC"
    else:
        raise ValueError("Unsupported inbox_state")

    if search and search.strip():
        token = f"%{search.strip().lower()}%"
        clauses.append(
            "(LOWER(company) LIKE ? OR LOWER(job_title) LIKE ? OR LOWER(location) LIKE ? OR LOWER(short_tldr) LIKE ?)"
        )
        params.extend([token, token, token, token])

    if evaluated_only:
        clauses.append("fit_score IS NOT NULL")

    if normalized_sort == "fit":
        # Unevaluated roles keep their relative order but sink below scored ones,
        # so "sort by fit" never buries a role the user simply has not checked yet.
        order_by = f"CASE WHEN fit_score IS NULL THEN 1 ELSE 0 END, fit_score DESC, {order_by}"

    conn = get_db_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT {DISCOVERED_ROLE_LIST_COLUMNS}
            FROM discovered_roles
            WHERE {' AND '.join(clauses)}
            ORDER BY {order_by}
            LIMIT ? OFFSET ?
            """,
            (*params, limit, offset),
        ).fetchall()
        return [_normalize_discovered_role_row(row) for row in rows]
    finally:
        conn.close()


def record_discovered_role_feedback_for_user(
    user_id: int,
    role_id: int,
    decision: str,
    reasons: Optional[Sequence[str]],
    comment: Optional[str],
) -> Dict[str, Any]:
    now = _utcnow()
    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO discovered_role_feedback (
                user_id, discovered_role_id, decision, reasons_json, comment, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_id, role_id, decision, _json_dumps(list(reasons or [])), (comment or None), now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM discovered_role_feedback WHERE id = ? AND user_id = ?",
            (cursor.lastrowid, user_id),
        ).fetchone()
        return _normalize_discovered_feedback_row(row) if row else {}
    finally:
        conn.close()


def list_discovered_role_feedback_for_user(user_id: int, role_id: int, limit: int = 5) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT *
            FROM discovered_role_feedback
            WHERE user_id = ? AND discovered_role_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (user_id, role_id, limit),
        ).fetchall()
        return [_normalize_discovered_feedback_row(row) for row in rows]
    finally:
        conn.close()


def update_discovered_role_inbox_state_for_user(user_id: int, role_id: int, inbox_state: str) -> Dict[str, Any]:
    normalized_state = (inbox_state or "").strip().lower()
    if normalized_state not in DISCOVERED_ROLE_INBOX_STATES:
        raise ValueError("Unsupported inbox_state")
    now = _utcnow()
    conn = get_db_connection()
    try:
        conn.execute(
            """
            UPDATE discovered_roles
            SET inbox_state = ?, updated_at = ?
            WHERE user_id = ? AND id = ?
            """,
            (normalized_state, now, user_id, role_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM discovered_roles WHERE user_id = ? AND id = ?", (user_id, role_id)).fetchone()
        return _normalize_discovered_role_row(row) if row else {}
    finally:
        conn.close()


def save_discovered_role_fit_for_user(
    user_id: int,
    role_id: int,
    evaluation: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist a fit evaluation on a discovered role so the inbox can show and sort by it."""
    now = _utcnow()
    score = evaluation.get("score")
    should_apply = evaluation.get("should_apply")
    conn = get_db_connection()
    try:
        conn.execute(
            """
            UPDATE discovered_roles
            SET fit_score = ?,
                fit_should_apply = ?,
                fit_evaluation_json = ?,
                fit_evaluated_at = ?,
                updated_at = ?
            WHERE user_id = ? AND id = ?
            """,
            (
                float(score) if score is not None else None,
                int(bool(should_apply)) if should_apply is not None else None,
                _json_dumps(evaluation),
                now,
                now,
                user_id,
                role_id,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM discovered_roles WHERE user_id = ? AND id = ?", (user_id, role_id)).fetchone()
        return _normalize_discovered_role_row(row) if row else {}
    finally:
        conn.close()


def mark_discovered_role_opened_in_tailor_for_user(user_id: int, role_id: int) -> Dict[str, Any]:
    now = _utcnow()
    conn = get_db_connection()
    try:
        conn.execute(
            """
            UPDATE discovered_roles
            SET opened_in_tailor_at = ?, updated_at = ?
            WHERE user_id = ? AND id = ?
            """,
            (now, now, user_id, role_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM discovered_roles WHERE user_id = ? AND id = ?", (user_id, role_id)).fetchone()
        return _normalize_discovered_role_row(row) if row else {}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# search briefs
# ---------------------------------------------------------------------------

BRIEF_PROPOSAL_STATUSES = {"proposed", "accepted", "rejected"}
BRIEF_PROPOSAL_DECISIONS = {"accepted", "rejected"}


def _normalize_brief_row(row: sqlite3.Row) -> Dict[str, Any]:
    payload = dict(row)
    payload["derived_criteria"] = _json_loads(payload.pop("derived_criteria_json", "{}"), {})
    return payload


def _normalize_brief_proposal_row(row: sqlite3.Row) -> Dict[str, Any]:
    payload = dict(row)
    payload["evidence"] = _json_loads(payload.pop("evidence_json", "[]"), [])
    return payload


def save_brief(user_id: int, body_yaml: str, derived_criteria: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Create a new, immutable brief version. The first version is 1; each call after

    that creates max(existing version) + 1. This never rewrites an existing version --
    edits always create a new row, per the plan's "accepted brief is immutable" rule.
    """
    now = _utcnow()
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT MAX(version) AS max_version FROM briefs WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        next_version = (row["max_version"] or 0) + 1
        cursor = conn.execute(
            """
            INSERT INTO briefs (
                user_id, version, body_yaml, derived_criteria_json, created_at, accepted_at
            ) VALUES (?, ?, ?, ?, ?, NULL)
            """,
            (user_id, next_version, body_yaml, json.dumps(derived_criteria or {}), now),
        )
        conn.commit()
        saved = conn.execute("SELECT * FROM briefs WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _normalize_brief_row(saved)
    finally:
        conn.close()


def accept_brief(user_id: int, version: int) -> Dict[str, Any]:
    """Stamp `accepted_at` on a brief version, making it immutable and eligible to

    become the active brief. Raises ValueError if the version does not exist.
    """
    now = _utcnow()
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT id FROM briefs WHERE user_id = ? AND version = ?",
            (user_id, version),
        ).fetchone()
        if not row:
            raise ValueError(f"Unknown brief version {version} for user {user_id}")
        conn.execute(
            "UPDATE briefs SET accepted_at = ? WHERE id = ?",
            (now, row["id"]),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM briefs WHERE id = ?", (row["id"],)).fetchone()
        return _normalize_brief_row(updated)
    finally:
        conn.close()


def set_brief_criteria(user_id: int, version: int, derived_criteria: Dict[str, Any]) -> Dict[str, Any]:
    """Store compiled search criteria on an existing brief version.

    Raises ValueError if the version does not exist, or if it is already accepted --
    an accepted brief version is immutable, full stop.
    """
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT id, accepted_at FROM briefs WHERE user_id = ? AND version = ?",
            (user_id, version),
        ).fetchone()
        if not row:
            raise ValueError(f"Unknown brief version {version} for user {user_id}")
        if row["accepted_at"]:
            raise ValueError(f"Brief version {version} for user {user_id} is accepted and immutable")
        conn.execute(
            "UPDATE briefs SET derived_criteria_json = ? WHERE id = ?",
            (json.dumps(derived_criteria or {}), row["id"]),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM briefs WHERE id = ?", (row["id"],)).fetchone()
        return _normalize_brief_row(updated)
    finally:
        conn.close()


def get_active_brief(user_id: int) -> Optional[Dict[str, Any]]:
    """Return the highest-version accepted brief, or None if the user has never accepted one."""
    conn = get_db_connection()
    try:
        row = conn.execute(
            """
            SELECT * FROM briefs
            WHERE user_id = ? AND accepted_at IS NOT NULL
            ORDER BY version DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()
        return _normalize_brief_row(row) if row else None
    finally:
        conn.close()


def get_brief_version(user_id: int, version: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM briefs WHERE user_id = ? AND version = ?",
            (user_id, version),
        ).fetchone()
        return _normalize_brief_row(row) if row else None
    finally:
        conn.close()


def list_brief_versions(user_id: int) -> List[Dict[str, Any]]:
    """Return every brief version for the user, newest first."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM briefs WHERE user_id = ? ORDER BY version DESC",
            (user_id,),
        ).fetchall()
        return [_normalize_brief_row(row) for row in rows]
    finally:
        conn.close()


def create_brief_proposal(
    user_id: int,
    brief_id: int,
    diff_yaml: str,
    rationale: str,
    evidence: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    now = _utcnow()
    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO brief_edit_proposals (
                user_id, brief_id, diff_yaml, rationale, evidence_json, status, created_at, decided_at
            ) VALUES (?, ?, ?, ?, ?, 'proposed', ?, NULL)
            """,
            (user_id, brief_id, diff_yaml, rationale, _json_dumps(evidence), now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM brief_edit_proposals WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _normalize_brief_proposal_row(row)
    finally:
        conn.close()


def list_brief_proposals(user_id: int, status: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        if status:
            rows = conn.execute(
                """
                SELECT * FROM brief_edit_proposals
                WHERE user_id = ? AND status = ?
                ORDER BY created_at DESC, id DESC
                """,
                (user_id, status),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM brief_edit_proposals WHERE user_id = ? ORDER BY created_at DESC, id DESC",
                (user_id,),
            ).fetchall()
        return [_normalize_brief_proposal_row(row) for row in rows]
    finally:
        conn.close()


def decide_brief_proposal(proposal_id: int, status: str) -> Dict[str, Any]:
    """Accept or reject a brief edit proposal. Raises ValueError for any status other

    than 'accepted' or 'rejected', or for an unknown proposal id.
    """
    normalized = (status or "").strip().lower()
    if normalized not in BRIEF_PROPOSAL_DECISIONS:
        raise ValueError(f"Unsupported proposal decision: {status!r}")
    now = _utcnow()
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT id FROM brief_edit_proposals WHERE id = ?", (proposal_id,)).fetchone()
        if not row:
            raise ValueError(f"Unknown brief proposal {proposal_id}")
        conn.execute(
            "UPDATE brief_edit_proposals SET status = ?, decided_at = ? WHERE id = ?",
            (normalized, now, proposal_id),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM brief_edit_proposals WHERE id = ?", (proposal_id,)).fetchone()
        return _normalize_brief_proposal_row(updated)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Companies and company evidence
# ---------------------------------------------------------------------------

# Rank companies.added_by so a re-seed from config/discovery_sources.yml (added_by=
# 'catalog') can never clobber a company a script curated or a session deliberately
# added. upsert_company only ever moves this value "up".
COMPANY_ADDED_BY_RANK = {"catalog": 0, "script": 1, "session": 2}


def _normalize_company_row(row: sqlite3.Row) -> Dict[str, Any]:
    payload = dict(row)
    payload["tags"] = _json_loads(payload.pop("tags_json", "[]"), [])
    payload["enabled"] = bool(payload.get("enabled"))
    return payload


def upsert_company(
    name: str,
    *,
    provider: Optional[str] = None,
    careers_url: Optional[str] = None,
    api_url: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    sponsorship_policy: Optional[str] = None,
    enabled: Optional[bool] = None,
    added_by: str = "catalog",
) -> Dict[str, Any]:
    """Insert a company on a new name; on an existing name (case-insensitive), update

    only the fields explicitly passed (None means "leave alone"). Calling this twice
    with the same arguments leaves exactly one row -- this is the idempotency the
    catalog seeding step and `company_add` both depend on.
    """
    normalized_name = (name or "").strip()
    if not normalized_name:
        raise ValueError("company name is required")
    now = _utcnow()
    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT * FROM companies WHERE LOWER(name) = LOWER(?)",
            (normalized_name,),
        ).fetchone()
        if existing:
            updates: List[str] = []
            params: List[Any] = []
            if provider is not None:
                updates.append("provider = ?")
                params.append(provider)
            if careers_url is not None:
                updates.append("careers_url = ?")
                params.append(careers_url)
            if api_url is not None:
                updates.append("api_url = ?")
                params.append(api_url)
            if tags is not None:
                updates.append("tags_json = ?")
                params.append(_json_dumps(list(tags)))
            if sponsorship_policy is not None:
                updates.append("sponsorship_policy = ?")
                params.append(sponsorship_policy)
            if enabled is not None:
                updates.append("enabled = ?")
                params.append(int(bool(enabled)))
            existing_rank = COMPANY_ADDED_BY_RANK.get(existing["added_by"], 0)
            incoming_rank = COMPANY_ADDED_BY_RANK.get(added_by, 0)
            if incoming_rank > existing_rank:
                updates.append("added_by = ?")
                params.append(added_by)
            if updates:
                params.append(existing["id"])
                conn.execute(f"UPDATE companies SET {', '.join(updates)} WHERE id = ?", params)
                conn.commit()
            row = conn.execute("SELECT * FROM companies WHERE id = ?", (existing["id"],)).fetchone()
        else:
            cursor = conn.execute(
                """
                INSERT INTO companies (
                    name, enabled, provider, careers_url, api_url, tags_json,
                    sponsorship_policy, added_by, added_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized_name,
                    int(bool(enabled)) if enabled is not None else 1,
                    provider,
                    careers_url,
                    api_url,
                    _json_dumps(list(tags) if tags is not None else []),
                    sponsorship_policy or "unknown",
                    added_by,
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM companies WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _normalize_company_row(row)
    finally:
        conn.close()


def get_company(name: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT * FROM companies WHERE LOWER(name) = LOWER(?)",
            ((name or "").strip(),),
        ).fetchone()
        return _normalize_company_row(row) if row else None
    finally:
        conn.close()


def list_companies(*, enabled: Optional[bool] = None, added_by: Optional[str] = None) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if enabled is not None:
        clauses.append("enabled = ?")
        params.append(int(bool(enabled)))
    if added_by is not None:
        clauses.append("added_by = ?")
        params.append(added_by)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            f"SELECT * FROM companies {where} ORDER BY LOWER(name)",
            params,
        ).fetchall()
        return [_normalize_company_row(row) for row in rows]
    finally:
        conn.close()


COMPANY_EVIDENCE_KINDS = {"stated", "inferred", "not_found"}


def record_company_evidence(
    company_id: int,
    question: str,
    answer: str,
    source_url: str,
    *,
    kind: str = "stated",
    quote: Optional[str] = None,
    confidence: float = 0.0,
    captured_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist one company_evidence row. `answer` stores the answer, nothing more --

    `kind` (stated/inferred/not_found -- company.evidence rule 3's distinction
    between what the company states and what the session infers) lives in its
    own column, the same way `triage_quote` got its own column instead of
    being folded into `triage_reason`: a `kind` value cannot be filtered or
    counted in SQL while it lives inside prose, and an answer that legitimately
    begins with e.g. "[stated] " would otherwise round-trip corrupted.
    """
    normalized_kind = (kind or "").strip().lower()
    if normalized_kind not in COMPANY_EVIDENCE_KINDS:
        raise ValueError(f"Unsupported company_evidence kind: {kind!r}")
    now = captured_at or _utcnow()
    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO company_evidence (
                company_id, question, answer, kind, source_url, quote, confidence, captured_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (company_id, question, answer, normalized_kind, source_url, quote, float(confidence or 0.0), now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM company_evidence WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row) if row else {}
    finally:
        conn.close()


def list_company_evidence(
    company_id: int,
    *,
    question: Optional[str] = None,
    stale_after_days: int = 180,
) -> List[Dict[str, Any]]:
    """Return evidence rows for a company. Rows are never dropped for being old --

    each returned dict carries `stale: True` when `captured_at` is older than
    `stale_after_days`, so the caller can display and discount it rather than the
    store silently hiding it.
    """
    conn = get_db_connection()
    try:
        if question:
            rows = conn.execute(
                """
                SELECT * FROM company_evidence
                WHERE company_id = ? AND question = ?
                ORDER BY captured_at DESC, id DESC
                """,
                (company_id, question),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM company_evidence WHERE company_id = ? ORDER BY captured_at DESC, id DESC",
                (company_id,),
            ).fetchall()
        cutoff = datetime.now(timezone.utc) - timedelta(days=stale_after_days)
        results: List[Dict[str, Any]] = []
        for row in rows:
            payload = dict(row)
            captured_at = payload.get("captured_at")
            is_stale = False
            if captured_at:
                try:
                    captured_dt = datetime.fromisoformat(captured_at)
                    if captured_dt.tzinfo is None:
                        captured_dt = captured_dt.replace(tzinfo=timezone.utc)
                    is_stale = captured_dt < cutoff
                except ValueError:
                    # An unparseable captured_at is not evidence of freshness -- the
                    # whole point of the marker is that the caller discounts what it
                    # cannot date, so a garbage timestamp must read as stale, not as
                    # newer than a readable 200-day-old one.
                    is_stale = True
            payload["stale"] = is_stale
            results.append(payload)
        return results
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Role sightings
# ---------------------------------------------------------------------------


def record_role_sighting(
    role_id: int,
    source: str,
    *,
    body_hash: Optional[str] = None,
    req_id: Optional[str] = None,
    seen_at: Optional[str] = None,
) -> Dict[str, Any]:
    now = seen_at or _utcnow()
    conn = get_db_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO role_sightings (role_id, seen_at, source, body_hash, req_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            (role_id, now, source, body_hash, req_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM role_sightings WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row) if row else {}
    finally:
        conn.close()


def list_sightings_for_roles(role_ids: Sequence[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Batch read of sightings, so a freshness sweep over many roles does not

    issue one query per role. Every requested id is present in the result, mapped to
    an empty list when it has no sightings.
    """
    ids = [int(role_id) for role_id in role_ids]
    if not ids:
        return {}
    conn = get_db_connection()
    try:
        placeholders = ",".join("?" for _ in ids)
        rows = conn.execute(
            f"""
            SELECT * FROM role_sightings
            WHERE role_id IN ({placeholders})
            ORDER BY role_id ASC, seen_at ASC, id ASC
            """,
            ids,
        ).fetchall()
        results: Dict[int, List[Dict[str, Any]]] = {role_id: [] for role_id in ids}
        for row in rows:
            payload = dict(row)
            results.setdefault(payload["role_id"], []).append(payload)
        return results
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Role triage and freshness
# ---------------------------------------------------------------------------

DISCOVERED_ROLE_TRIAGE_VERDICTS = {"core", "adjacent", "unrelated", "unclear"}


def set_role_triage(
    user_id: int,
    role_id: int,
    verdict: str,
    reason: str,
    *,
    quote: Optional[str] = None,
    brief_version: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Record a session-produced triage verdict on a discovered role.

    `triage_quote` is a fifth: the quote is evidence backing the verdict (see
    discover.triage.md rule 3 and the "no supporting quote" rejection rule), and
    evidence must round-trip intact rather than being folded into a text field it
    could corrupt or hide inside.
    """
    normalized_verdict = (verdict or "").strip().lower()
    if normalized_verdict not in DISCOVERED_ROLE_TRIAGE_VERDICTS:
        raise ValueError(f"Unsupported triage verdict: {verdict!r}")
    now = _utcnow()
    stored_reason = (reason or "").strip()
    conn = get_db_connection()
    try:
        conn.execute(
            """
            UPDATE discovered_roles
            SET triage_verdict = ?, triage_reason = ?, triage_quote = ?, brief_version = ?, updated_at = ?
            WHERE user_id = ? AND id = ?
            """,
            (normalized_verdict, stored_reason, quote, brief_version, now, user_id, role_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM discovered_roles WHERE user_id = ? AND id = ?",
            (user_id, role_id),
        ).fetchone()
        return _normalize_discovered_role_row(row) if row else None
    finally:
        conn.close()


def set_role_freshness(role_id: int, freshness: Dict[str, Any]) -> None:
    """Store freshness evidence (age, repost count, etc. -- see freshness.py) on a role.

    Not user-scoped: a role's sighting history is a property of the posting, not of
    the viewing user.
    """
    now = _utcnow()
    conn = get_db_connection()
    try:
        conn.execute(
            "UPDATE discovered_roles SET freshness_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(freshness or {}), now, role_id),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Pipeline runs
# ---------------------------------------------------------------------------

PIPELINE_RUN_STATUSES = {"awaiting_completion", "running", "completed", "failed"}
PIPELINE_RUN_UPDATABLE_FIELDS = {"status", "context", "completed_steps", "tape", "pending_task", "error"}


def _normalize_pipeline_run_row(row: sqlite3.Row) -> Dict[str, Any]:
    payload = dict(row)
    payload["context"] = _json_loads(payload.pop("context_json", "{}"), {})
    payload["completed_steps"] = _json_loads(payload.pop("completed_steps_json", "[]"), [])
    payload["tape"] = _json_loads(payload.pop("tape_json", "[]"), [])
    payload["pending_task"] = _json_loads(payload.pop("pending_task_json", None), None)
    return payload


def create_pipeline_run(
    run_id: str,
    pipeline: str,
    *,
    user_id: Optional[int] = None,
    context: Dict[str, Any],
    completed_steps: Optional[List[Any]] = None,
    tape: Optional[List[Any]] = None,
    pending_task: Optional[Dict[str, Any]] = None,
    status: str = "awaiting_completion",
) -> Dict[str, Any]:
    if status not in PIPELINE_RUN_STATUSES:
        raise ValueError(f"Unsupported pipeline run status: {status!r}")
    now = _utcnow()
    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO pipeline_runs (
                run_id, user_id, pipeline, status, context_json, completed_steps_json,
                tape_json, pending_task_json, error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                run_id,
                user_id,
                pipeline,
                status,
                json.dumps(context or {}),
                _json_dumps(completed_steps),
                _json_dumps(tape),
                json.dumps(pending_task) if pending_task is not None else None,
                now,
                now,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _normalize_pipeline_run_row(row)
    finally:
        conn.close()


def get_pipeline_run(run_id: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _normalize_pipeline_run_row(row) if row else None
    finally:
        conn.close()


def update_pipeline_run(run_id: str, **fields: Any) -> Dict[str, Any]:
    """Update a pipeline run in place. Accepts any of status, context, completed_steps,

    tape, pending_task, error as keyword arguments; stamps updated_at unconditionally.
    Raises ValueError for an unrecognised field name or an unknown run_id.
    """
    unknown = set(fields) - PIPELINE_RUN_UPDATABLE_FIELDS
    if unknown:
        raise ValueError(f"Unknown pipeline_runs field(s): {', '.join(sorted(unknown))}")
    if "status" in fields and fields["status"] not in PIPELINE_RUN_STATUSES:
        raise ValueError(f"Unsupported pipeline run status: {fields['status']!r}")
    now = _utcnow()
    conn = get_db_connection()
    try:
        existing = conn.execute("SELECT id FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
        if not existing:
            raise ValueError(f"Unknown pipeline run {run_id!r}")
        updates: List[str] = ["updated_at = ?"]
        params: List[Any] = [now]
        if "status" in fields:
            updates.append("status = ?")
            params.append(fields["status"])
        if "context" in fields:
            updates.append("context_json = ?")
            params.append(json.dumps(fields["context"] or {}))
        if "completed_steps" in fields:
            updates.append("completed_steps_json = ?")
            params.append(_json_dumps(fields["completed_steps"]))
        if "tape" in fields:
            updates.append("tape_json = ?")
            params.append(_json_dumps(fields["tape"]))
        if "pending_task" in fields:
            pending_task = fields["pending_task"]
            updates.append("pending_task_json = ?")
            params.append(json.dumps(pending_task) if pending_task is not None else None)
        if "error" in fields:
            updates.append("error = ?")
            params.append(fields["error"])
        params.append(run_id)
        conn.execute(f"UPDATE pipeline_runs SET {', '.join(updates)} WHERE run_id = ?", params)
        conn.commit()
        row = conn.execute("SELECT * FROM pipeline_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _normalize_pipeline_run_row(row)
    finally:
        conn.close()


def record_application(
    job_title: str,
    company: str,
    user_id: int,
    job_url: Optional[str] = None,
    fit_score: Optional[int] = None,
) -> int:
    """Track an application, updating the existing row for the same company and title."""
    now = _utcnow()
    conn = get_db_connection()
    try:
        existing = conn.execute(
            """
            SELECT id FROM applications
            WHERE user_id = ? AND LOWER(TRIM(company)) = ? AND LOWER(TRIM(job_title)) = ?
            ORDER BY updated_at DESC LIMIT 1
            """,
            (user_id, company.strip().lower(), job_title.strip().lower()),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE applications
                SET application_date = ?, updated_at = ?,
                    job_url = COALESCE(?, job_url), fit_score = COALESCE(?, fit_score)
                WHERE id = ?
                """,
                (now, now, job_url, fit_score, existing["id"]),
            )
            app_id = existing["id"]
        else:
            app_id = conn.execute(
                """
                INSERT INTO applications
                (user_id, job_title, company, job_url, application_date, fit_score, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, job_title, company, job_url, now, fit_score, now, now),
            ).lastrowid
        conn.commit()
        return int(app_id)
    finally:
        conn.close()
