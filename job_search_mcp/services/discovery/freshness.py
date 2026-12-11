"""Freshness evidence derived from a posting's sighting history.

WHY THIS MODULE EXISTS
-----------------------
Every ATS exposes a `posted_at` field, and every ATS's `posted_at` is a fact the
company controls. A board that quietly bumps the date on every repost, or that
reopens a req the day after "filling" it, is not lying in a way any single fetch
can catch -- the single fetch only ever sees the current, freshly-dated copy.
What it cannot hide from is being *seen* repeatedly over time: the same
canonical posting, polled on different days, with its own body hash and its own
ATS-issued req id at each poll. `role_sightings` (see
`job_search_mcp/storage/user_store.py`) is that poll-by-poll record. This module
turns it into the kind of evidence a human glances at before trusting a listing:
how long has this actually been open, has it been reposted, is the board
carrying a pile of near-identical reqs, did it vanish and come back, did the
text change without the date moving.

WHAT THIS MODULE REFUSES TO DO
-------------------------------
It does not decide whether a posting is a "ghost job." There is no `is_ghost`
field here, no ghost score, no `legitimate`/`suspicious` flag, and there must
never be one. Three reasons, not one:

1. Nobody can actually detect a ghost job from sighting metadata alone -- a
   90-day-old req might be a company slow to fill a genuinely open role, or it
   might be evergreen-pipeline theatre. The sightings can't tell those apart;
   only a human weighing context can.
2. A verdict is sticky in a way evidence is not. The moment a boolean exists,
   every caller downstream -- the ranking, the summary card, the next model
   call in the pipeline -- will read it as ground truth and stop looking at the
   evidence it was computed from. The evidence gets thrown away in practice
   even though the code keeps it, because nobody re-derives a judgement that
   already has a field.
3. It would be a guess wearing a fact's clothes. `days_since_first_sighting`,
   `repost_count`, `board_duplicates`, `resurrections` and `body_drift` are all
   *observations* -- they are true or false (or a count) regardless of who is
   looking at them, and they stay true even when the human's conclusion from
   them would differ from another human's. A verdict is not an observation; it
   is this module's opinion smuggled in as data. Keep the opinion out and the
   evidence stays trustworthy indefinitely, including to whatever replaces this
   module later.

If you are adding a field here, ask whether it is still true after the reader
disagrees with your conclusion. If it would stop being useful the moment
someone reached a different conclusion than you did, it is a verdict and it
does not belong in this file.

MECHANICS
---------
Every function here is pure: it takes sighting dicts (as returned by
`list_sightings_for_roles`) and, where relevant, role
dicts, and returns evidence. Nothing in this module opens a database
connection, calls a model, or makes a network request -- the one exception is
`compute_freshness_for_roles`, the batch convenience wrapper, which calls
`list_sightings_for_roles` because fetching per-role sightings one at a time
from a sweep-sized batch would be needlessly slow; it still touches nothing
else. "Now" is always an injectable parameter defaulting to the real clock, so
every date-dependent function is deterministic under test.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Mapping, MutableMapping, Optional, Sequence

from ...storage.user_store import list_sightings_for_roles

# A gap between consecutive sightings longer than this counts as a
# "resurrection" candidate (seen, absent, seen again) rather than ordinary
# sweep-to-sweep jitter.
#
# JUDGEMENT CALL (plan rule 6: document the assumption, don't stall on it):
# this codebase has no fixed polling cadence yet -- scheduled sweeps are
# not built, so today a "poll" happens whenever a session runs a
# search. Five days is chosen to comfortably absorb a user going a full working
# week between sessions without that silence alone reading as a resurrection,
# while staying far short of the multi-week silence that actually suggests a
# req vanished and came back. Callers with a real cron cadence should
# pass a smaller, cadence-derived value.
DEFAULT_GAP_DAYS = 5

# Two titles at the same company are treated as "near-identical" when their
# normalized similarity ratio meets this threshold.
#
# JUDGEMENT CALL: chosen by reasoning about the shape of the two cases this
# needs to separate, not by tuning against a labelled set (none exists yet).
# Duplicate-req pairs that differ only by a level suffix or a trailing req
# code ("Staff Backend Engineer" vs "Staff Backend Engineer II") score in the
# 0.90-0.97 range under `difflib.SequenceMatcher.ratio()` after normalization.
# Genuinely different roles at the same company ("Backend Engineer" vs
# "Frontend Engineer") score roughly 0.55-0.70. 0.88 sits in the gap between
# them, closer to the duplicate cluster so a borderline near-miss is still
# surfaced as evidence rather than silently dropped.
DEFAULT_TITLE_SIMILARITY_THRESHOLD = 0.88

_PAREN_RE = re.compile(r"\([^)]*\)")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_title(title: Optional[str]) -> str:
    """Lowercase, strip parenthetical asides and punctuation, collapse whitespace.

    Used only for near-identical comparison in `board_duplicates`. Intentionally
    naive -- it does not know about seniority ladders or role families the way
    `role_families.py` does, because normalizing that far would blur the line
    between "the same req, reworded" and "a materially different role."
    """
    text = (title or "").lower()
    text = _PAREN_RE.sub(" ", text)
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def _parse_timestamp(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _sorted_sightings(sightings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sightings in chronological order, oldest first.

    An unparseable `seen_at` sorts to the front rather than raising -- the same
    defensive posture `list_company_evidence` takes with `captured_at`: a
    sighting we cannot date is worse evidence, not better, so it must not land
    at the end of the series and masquerade as the most recent poll.
    """

    def _key(sighting: Mapping[str, Any]) -> tuple[datetime, int]:
        parsed = _parse_timestamp(sighting.get("seen_at"))
        return (parsed or datetime.min.replace(tzinfo=timezone.utc), int(sighting.get("id") or 0))

    return sorted((dict(sighting) for sighting in sightings), key=_key)


def days_since_first_sighting(
    sightings: Sequence[Mapping[str, Any]],
    *,
    now: Optional[datetime] = None,
) -> Optional[int]:
    """The honest age of a posting: days since we first saw it ourselves.

    Deliberately independent of the role's `posted_at` -- that field is exactly
    what this function exists to cross-check, not a fallback for it. `None`
    when there is no sighting history to measure from.
    """
    ordered = _sorted_sightings(sightings)
    if not ordered:
        return None
    first_seen = _parse_timestamp(ordered[0].get("seen_at"))
    if first_seen is None:
        return None
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return max(0, (current - first_seen).days)


def repost_count(sightings: Sequence[Mapping[str, Any]]) -> int:
    """How many times the req id changed across this role's own sighting history.

    Sightings with no recorded `req_id` are ignored -- a missing req id is not
    evidence of a repost, it is evidence the poller had nothing to record.
    Consecutive sightings sharing a req id collapse to one run before counting,
    so a req id flickering `A, A, B, B, A` (a poller race, not three reposts)
    still reports the honest number of *transitions*, not the number of polls.
    """
    ordered = _sorted_sightings(sightings)
    req_ids = [sighting.get("req_id") for sighting in ordered if sighting.get("req_id")]
    if not req_ids:
        return 0
    collapsed = [req_ids[0]]
    for req_id in req_ids[1:]:
        if req_id != collapsed[-1]:
            collapsed.append(req_id)
    return max(0, len(collapsed) - 1)


def resurrections(
    sightings: Sequence[Mapping[str, Any]],
    *,
    gap_days: int = DEFAULT_GAP_DAYS,
) -> list[dict[str, Any]]:
    """Gaps in the sighting series: seen, absent for a stretch, seen again.

    Returns one entry per gap wider than `gap_days`, in chronological order.
    This reports the gap itself, not a conclusion about why the posting
    vanished and returned -- it could be a re-listing, a board hiccup, or a
    poller outage, and this function has no way to tell those apart.
    """
    ordered = _sorted_sightings(sightings)
    gaps: list[dict[str, Any]] = []
    previous: Optional[datetime] = None
    for sighting in ordered:
        seen_at = _parse_timestamp(sighting.get("seen_at"))
        if seen_at is None:
            continue
        if previous is not None:
            gap_length = (seen_at - previous).days
            if gap_length > gap_days:
                gaps.append(
                    {
                        "gap_start": previous.isoformat(),
                        "gap_end": seen_at.isoformat(),
                        "gap_days": gap_length,
                    }
                )
        previous = seen_at
    return gaps


def body_drift(sightings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Whether the posting body changed while its req id held steady.

    Grouped by `req_id`: a `body_hash` that changes *within* one req id is
    drift -- the same posting slot silently rewrote its text without a new
    posting date to announce it. A `body_hash` that changes *across* a req id
    change is an ordinary repost, not drift, and is left to `repost_count`.

    JUDGEMENT CALL: sightings with no `req_id` recorded at all are lumped into
    one shared group, on the assumption (plan rule 6) that a board mixing
    req-id-tracked and untracked polls is rare enough that lumping is a safer
    default than silently dropping the comparison.

    `changed` is a boolean, and that is fine -- it is an observation ("the text
    changed"), not a judgement about what the change means. See the module
    docstring for the line between the two.
    """
    ordered = _sorted_sightings(sightings)
    groups: dict[Any, list[dict[str, Any]]] = {}
    for sighting in ordered:
        groups.setdefault(sighting.get("req_id"), []).append(sighting)

    events: list[dict[str, Any]] = []
    for req_id, group in groups.items():
        last_hash: Optional[str] = None
        for sighting in group:
            current_hash = sighting.get("body_hash")
            if not current_hash:
                continue
            if last_hash is not None and current_hash != last_hash:
                events.append(
                    {
                        "req_id": req_id,
                        "seen_at": sighting.get("seen_at"),
                        "from_hash": last_hash,
                        "to_hash": current_hash,
                    }
                )
            last_hash = current_hash
    events.sort(key=lambda event: event.get("seen_at") or "")
    return {"changed": bool(events), "events": events}


def board_duplicates(
    role: Mapping[str, Any],
    other_open_roles: Sequence[Mapping[str, Any]],
    *,
    title_similarity_threshold: float = DEFAULT_TITLE_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """How many other currently-open reqs at this company read as the same role.

    `other_open_roles` is the candidate pool to compare against -- typically
    every other role from the same sweep. A candidate counts only when it
    shares the subject role's company (case-insensitively) and its normalized
    title similarity meets `title_similarity_threshold`; a candidate explicitly
    marked `is_open: False` is excluded, on the reasoning that a req that has
    already closed is not evidence of the board *currently* carrying a pile of
    duplicates, only that it once did.
    """
    company = str(role.get("company") or "").strip().lower()
    role_id = role.get("id", role.get("role_id"))
    job_title = role.get("job_title") or role.get("title") or ""

    matches: list[dict[str, Any]] = []
    if company:
        for other in other_open_roles:
            other_id = other.get("id", other.get("role_id"))
            if role_id is not None and other_id is not None and other_id == role_id:
                continue
            if str(other.get("company") or "").strip().lower() != company:
                continue
            if other.get("is_open") is False:
                continue
            other_title = other.get("job_title") or other.get("title") or ""
            similarity = SequenceMatcher(None, normalize_title(job_title), normalize_title(other_title)).ratio()
            if similarity >= title_similarity_threshold:
                matches.append({"role_id": other_id, "job_title": other_title, "similarity": round(similarity, 3)})

    matches.sort(key=lambda match: (-match["similarity"], str(match.get("job_title") or "")))
    return {"count": len(matches), "matches": matches}


def summarize(evidence: Mapping[str, Any]) -> str:
    """The one-line human summary, e.g. "first seen 94 days ago · reposted 2× · 7 near-identical reqs".

    Pure formatting over an evidence dict -- safe to call again on a
    `freshness_json` blob pulled back out of storage without recomputing
    anything.
    """
    parts: list[str] = []

    age = evidence.get("days_since_first_sighting")
    if age is None:
        parts.append("age unknown")
    else:
        parts.append("first seen today" if age == 0 else f"first seen {age} day{'' if age == 1 else 's'} ago")

    reposts = evidence.get("repost_count") or 0
    if reposts:
        parts.append(f"reposted {reposts}×")

    resurrection_count = evidence.get("resurrection_count") or 0
    if resurrection_count:
        parts.append(f"resurrected {resurrection_count}×")

    duplicate_count = evidence.get("board_duplicates") or 0
    if duplicate_count:
        noun = "near-identical req" if duplicate_count == 1 else "near-identical reqs"
        parts.append(f"{duplicate_count} {noun}")

    if evidence.get("body_drift"):
        parts.append("body changed without a new posting date")

    return " · ".join(parts)


def compute_role_freshness(
    role: Mapping[str, Any],
    sightings: Sequence[Mapping[str, Any]],
    *,
    other_open_roles: Optional[Sequence[Mapping[str, Any]]] = None,
    now: Optional[datetime] = None,
    gap_days: int = DEFAULT_GAP_DAYS,
    title_similarity_threshold: float = DEFAULT_TITLE_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Assemble every piece of freshness evidence for one role.

    `role` needs only `id`/`role_id` and `company`/`job_title` -- it is not
    read for `posted_at`, which is the point (see `days_since_first_sighting`).
    `other_open_roles` is optional context for `board_duplicates`; without it
    that field is honestly `0`, not a guess.

    Returns a plain dict, JSON-serializable as-is for `set_role_freshness`.
    Every key is evidence. See the module docstring before adding a new one.
    """
    ordered = _sorted_sightings(sightings)
    first_seen = _parse_timestamp(ordered[0].get("seen_at")) if ordered else None
    last_seen = _parse_timestamp(ordered[-1].get("seen_at")) if ordered else None

    gaps = resurrections(ordered, gap_days=gap_days)
    drift = body_drift(ordered)
    duplicates = board_duplicates(role, other_open_roles or [], title_similarity_threshold=title_similarity_threshold)

    evidence: MutableMapping[str, Any] = {
        "days_since_first_sighting": days_since_first_sighting(ordered, now=now),
        "first_seen_at": first_seen.isoformat() if first_seen else None,
        "last_seen_at": last_seen.isoformat() if last_seen else None,
        "sighting_count": len(ordered),
        "repost_count": repost_count(ordered),
        "resurrection_count": len(gaps),
        "resurrections": gaps,
        "body_drift": drift["changed"],
        "body_drift_events": drift["events"],
        "board_duplicates": duplicates["count"],
        "board_duplicate_matches": duplicates["matches"],
    }
    evidence["summary"] = summarize(evidence)
    return dict(evidence)


def compute_freshness_for_roles(
    roles: Sequence[Mapping[str, Any]],
    *,
    now: Optional[datetime] = None,
    gap_days: int = DEFAULT_GAP_DAYS,
    title_similarity_threshold: float = DEFAULT_TITLE_SIMILARITY_THRESHOLD,
) -> dict[int, dict[str, Any]]:
    """Batch entry point: fetch sightings once and compute freshness for a set of roles.

    The one place in this module that touches storage, and it only reads --
    `list_sightings_for_roles` is a single indexed query instead of one query
    per role, which matters when this runs over a whole sweep's results.

    Every role in `roles` also becomes `board_duplicates` context for every
    *other* role in the same call, grouped by company. This means the cross-
    role comparison only sees the roles handed to it in this one call -- a
    role at the same company that wasn't part of this batch (e.g. it wasn't
    refetched this sweep) will not surface as a duplicate here even if it is
    still open. That undercounts rather than overcounts, which is the safe
    direction for evidence to be wrong in: missing evidence prompts a closer
    look, invented evidence prompts false confidence.
    """
    by_id: dict[int, dict[str, Any]] = {}
    for role in roles:
        role_id = role.get("id", role.get("role_id"))
        if role_id is None:
            continue
        by_id[int(role_id)] = dict(role)

    if not by_id:
        return {}

    sightings_by_role = list_sightings_for_roles(list(by_id.keys()))

    results: dict[int, dict[str, Any]] = {}
    for role_id, role in by_id.items():
        other_roles = [other for other_id, other in by_id.items() if other_id != role_id]
        results[role_id] = compute_role_freshness(
            role,
            sightings_by_role.get(role_id, []),
            other_open_roles=other_roles,
            now=now,
            gap_days=gap_days,
            title_similarity_threshold=title_similarity_threshold,
        )
    return results
