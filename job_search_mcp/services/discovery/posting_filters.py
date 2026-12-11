"""Optional exclusions a search brief can switch on; nothing here applies unless the brief names it.

Each entry matches the posting's whole text, except the discipline entries, which
match only the title and opening: a backend posting mentions "frontend" in
passing further down, while a frontend posting says so in its first sentences.
"""

from __future__ import annotations

import re
from typing import Dict, List, NamedTuple

OPENING_CHARS = 600


class PostingExclusion(NamedTuple):
    label: str
    patterns: tuple
    opening_only: bool = False


def _exclusion(label: str, *patterns: str, opening_only: bool = False) -> PostingExclusion:
    return PostingExclusion(label, tuple(re.compile(p, re.IGNORECASE) for p in patterns), opening_only)


POSTING_EXCLUSIONS: Dict[str, PostingExclusion] = {
    "clearance": _exclusion(
        "a security clearance",
        r"security clearance|\bTS/SCI\b|\bpolygraph\b|\bTop Secret\b|\bSecret clearance\b",
        r"\bmust be able to obtain (a )?(security )?clearance\b",
    ),
    "us_citizenship": _exclusion(
        "US citizenship",
        r"must be (a |an )?(US|U\.S\.) citizen|US citizenship (is )?required|U\.S\. citizenship (is )?required",
        r"must be a[n]?(?:\s*\(?[ivx]+\)?)?\s*(?:U\.?S\.?|United States)\s*(?:citizen|person|national)",
    ),
    "export_control": _exclusion(
        "export-control eligibility",
        r"\bITAR\b|\bEAR99\b|\bexport[- ]control(?:led|s)?\b|\bexport administration regulations\b",
    ),
    "no_sponsorship": _exclusion(
        "no visa sponsorship",
        r"not (be )?(able|willing) to sponsor|unable to sponsor|will not sponsor|no visa sponsorship"
        r"|without (visa )?sponsorship|do(es)? not (offer|provide) (visa )?sponsorship",
    ),
    "frontend_role": _exclusion(
        "a frontend role",
        r"\b(is )?looking for an? (frontend|front-end) engineer\b",
        r"\bwe are (seeking|hiring) an? (frontend|front-end) engineer\b",
        r"\b(frontend|front-end) engineer to (build|own|lead)\b",
        opening_only=True,
    ),
    "mobile_role": _exclusion(
        "a mobile role",
        r"\b(is )?looking for an? (mobile|ios|android) engineer\b",
        r"\bwe are (seeking|hiring) an? (mobile|ios|android) engineer\b",
        opening_only=True,
    ),
    "design_role": _exclusion(
        "a design role",
        r"\b(is )?looking for an? design engineer\b",
        r"\bbuild the design system\b",
        opening_only=True,
    ),
}


def exclusion_names() -> List[str]:
    return list(POSTING_EXCLUSIONS)


def posting_states(name: str, title: str, body: str) -> bool:
    """True when the posting's own text states the exclusion `name` describes."""
    exclusion = POSTING_EXCLUSIONS[name]
    text = f"{title} {body[:OPENING_CHARS]}" if exclusion.opening_only else f"{title} {body}"
    return any(pattern.search(text) for pattern in exclusion.patterns)
