"""Versioned SQLite-backed cache store for local-first workflow artifacts."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from ..storage.user_store import _utcnow, get_db_connection


class SQLiteCacheStore:
    """Persistent cache entries with metadata-aware invalidation."""

    def get(self, namespace: str, cache_key: str) -> Optional[Dict[str, Any]]:
        entry = self.peek(namespace, cache_key)
        if not entry:
            return None
        return entry["payload"]

    def peek(self, namespace: str, cache_key: str, *, include_expired: bool = False) -> Optional[Dict[str, Any]]:
        now = _utcnow()
        conn = get_db_connection()
        try:
            row = conn.execute(
                """
                SELECT payload_json, expires_at
                FROM cache_entries
                WHERE namespace = ? AND cache_key = ?
                """,
                (namespace, cache_key),
            ).fetchone()
            if not row:
                return None
            expires_at = row["expires_at"]
            is_expired = bool(expires_at and expires_at <= now)
            if is_expired and not include_expired:
                conn.execute(
                    "DELETE FROM cache_entries WHERE namespace = ? AND cache_key = ?",
                    (namespace, cache_key),
                )
                conn.commit()
                return None
            if not is_expired:
                conn.execute(
                    """
                    UPDATE cache_entries
                    SET last_used_at = ?, updated_at = ?
                    WHERE namespace = ? AND cache_key = ?
                    """,
                    (now, now, namespace, cache_key),
                )
                conn.commit()
            return {
                "payload": json.loads(row["payload_json"]),
                "expires_at": expires_at,
                "is_expired": is_expired,
            }
        finally:
            conn.close()

    def put(
        self,
        namespace: str,
        cache_key: str,
        payload: Dict[str, Any],
        *,
        expires_at: Optional[str] = None,
    ) -> None:
        """Store `payload` under (namespace, cache_key).

        No version or provenance metadata is stored: nothing reads it back.
        Any invalidation that depends on a schema, prompt, policy, provider or
        model version must put it in `cache_key`.
        """
        now = _utcnow()
        conn = get_db_connection()
        try:
            conn.execute(
                """
                INSERT INTO cache_entries (
                    namespace, cache_key, payload_json, created_at,
                    updated_at, last_used_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(namespace, cache_key)
                DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at,
                    last_used_at = excluded.last_used_at,
                    expires_at = excluded.expires_at
                """,
                (
                    namespace,
                    cache_key,
                    json.dumps(payload),
                    now,
                    now,
                    now,
                    expires_at,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def sweep_expired(self, namespace: Optional[str] = None) -> int:
        """Delete every entry past its TTL, not only ones read again.

        `peek` drops an expired row when that exact key is looked up, which
        never happens for a company dropped from the catalog or a query nobody
        repeats. Discovery feeds are megabytes each, so those rows were the
        bulk of the database: 425 MB across 319 rows, all of them expired.
        """
        now = _utcnow()
        conn = get_db_connection()
        try:
            if namespace:
                cursor = conn.execute(
                    "DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at <= ? AND namespace = ?",
                    (now, namespace),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now,),
                )
            conn.commit()
            return cursor.rowcount or 0
        finally:
            conn.close()

    def reclaim_space(self, min_free_pages: int = 1000) -> bool:
        """VACUUM when deletions have left enough free pages to be worth it.

        SQLite keeps freed pages in the file, so sweeping megabytes of feed
        cache does not shrink the database on its own. VACUUM rewrites it, and
        takes a write lock while it does -- call it from maintenance, never
        from a request.
        """
        conn = get_db_connection()
        try:
            free_pages = conn.execute("PRAGMA freelist_count").fetchone()[0]
            if free_pages < min_free_pages:
                return False
            conn.execute("VACUUM")
            return True
        finally:
            conn.close()

    def delete_namespace(self, namespace: str) -> None:
        conn = get_db_connection()
        try:
            conn.execute("DELETE FROM cache_entries WHERE namespace = ?", (namespace,))
            conn.commit()
        finally:
            conn.close()

    def clear_all(self) -> None:
        conn = get_db_connection()
        try:
            conn.execute("DELETE FROM cache_entries")
            conn.commit()
        finally:
            conn.close()


_cache_store: Optional[SQLiteCacheStore] = None


def get_cache_store() -> SQLiteCacheStore:
    global _cache_store
    if _cache_store is None:
        _cache_store = SQLiteCacheStore()
    return _cache_store
