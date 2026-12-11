"""Relative age labels for postings ("51 days ago"), computed from a timestamp.

Lives in utils so both the extractor and the storage layer can use it without
the store importing from services.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def parse_posted_at(posted_at: str | None) -> datetime | None:
    """`posted_at` as a UTC datetime, or None when it is absent or unparseable.

    Timestamps without an offset, and date-only strings ("2026-08-05"), are
    UTC: `astimezone` on a naive datetime would otherwise assume local time.
    """
    if not posted_at:
        return None
    try:
        dt = datetime.fromisoformat(str(posted_at).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def newest_first_key(posted_at: str | None) -> tuple[bool, float]:
    """Sort key putting the newest posting first and undated ones last.

    Compares parsed UTC instants, not the strings: `posted_at` mixes offsets
    and date-only values, so string order is not time order.
    """
    dt = parse_posted_at(posted_at)
    return (dt is None, -dt.timestamp() if dt else 0.0)


def relative_posted_label(posted_at: str | None, *, now: datetime | None = None) -> str | None:
    """Age of `posted_at` as of now, or None when it is absent or unparseable."""
    dt = parse_posted_at(posted_at)
    if dt is None:
        return None
    age = (now or datetime.now(timezone.utc)) - dt
    if age < timedelta(days=1):
        hours = max(1, int(age.total_seconds() // 3600))
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = max(1, age.days)
    return f"{days} day{'s' if days != 1 else ''} ago"
