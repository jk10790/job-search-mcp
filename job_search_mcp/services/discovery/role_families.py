from __future__ import annotations

import re


ROLE_FAMILY_EXPANSIONS: dict[str, list[str]] = {
    "software_engineering": [
        "software engineer",
        "software developer",
        "backend engineer",
        "backend developer",
        "back-end engineer",
        "back end engineer",
        "application engineer",
        "product engineer",
        "full stack engineer",
        "full-stack engineer",
        "fullstack engineer",
        "full stack developer",
        "full-stack developer",
        "fullstack developer",
    ],
    "frontend_web": [
        "frontend engineer",
        "front-end engineer",
        "front end engineer",
        "frontend developer",
        "front-end developer",
        "front end developer",
        "frontend software engineer",
        "front-end software engineer",
        "front end software engineer",
        "ui engineer",
        "ui developer",
        "web engineer",
        "web developer",
    ],
    "mobile": [
        "mobile engineer",
        "mobile developer",
        "mobile software engineer",
        "ios engineer",
        "ios developer",
        "ios software engineer",
        "android engineer",
        "android developer",
        "android software engineer",
    ],
    "qa_test": [
        "sdet",
        "qa engineer",
        "quality assurance engineer",
        "test engineer",
        "test automation engineer",
        "quality engineer",
        "software engineer in test",
    ],
    "security": [
        "security engineer",
        "security software engineer",
        "application security engineer",
        "appsec engineer",
        "product security engineer",
        "cloud security engineer",
        "detection engineer",
        "devsecops engineer",
    ],
    "engineering_management": [
        "engineering manager",
        "software engineering manager",
        "director of engineering",
        "head of engineering",
        "vp of engineering",
    ],
    "data_science_analytics": [
        "data scientist",
        "data analyst",
        "analytics engineer",
        "business intelligence analyst",
        "bi analyst",
    ],
    "design": [
        "product designer",
        "ux designer",
        "ui designer",
        "ux/ui designer",
        "ux researcher",
        "user experience designer",
    ],
    "platform_infrastructure": [
        "platform engineer",
        "infrastructure engineer",
        "site reliability engineer",
        "sre",
        "devops engineer",
        "production engineer",
    ],
    "data_ml_ai": [
        "data engineer",
        "machine learning engineer",
        "ml engineer",
        "data platform engineer",
        "ai engineer",
    ],
    "applied_ai_llmops": [
        "applied ai engineer",
        "llm engineer",
        "llmops engineer",
        "agent engineer",
        "ai systems engineer",
        "ai platform engineer",
    ],
    "product_technical_product": [
        "product manager",
        "technical product manager",
        "platform product manager",
        "ai product manager",
    ],
    "solutions_customer_engineering": [
        "solutions engineer",
        "customer engineer",
        "sales engineer",
        "forward deployed engineer",
        "implementation engineer",
    ],
}


def matched_family_variant(title: str, families: list[str] | None = None) -> tuple[str, str] | None:
    """The longest expansion variant a title states, and the family it belongs to.

    Longest wins so that "machine learning engineer" is not shadowed by a
    shorter variant of another family that happens to appear in the same title.
    `families` narrows the search to the families the user asked for; without it
    every family is considered.
    """
    candidates = families or list(ROLE_FAMILY_EXPANSIONS)
    best: tuple[str, str] | None = None
    lowered = str(title or "").lower()
    for family in candidates:
        for variant in ROLE_FAMILY_EXPANSIONS.get(family) or []:
            if variant in lowered and (best is None or len(variant) > len(best[1])):
                best = (family, variant)
    return best


def classify_archetype(title: str, text: str = "") -> str:
    """Best-fitting role family for a posting.

    The title decides whenever it states a variant: it is the one field written
    to describe this role and nothing else. Body text is a fallback only, and
    even then families are scored by how many distinct variants they hit rather
    than taken first-match — nearly every engineering posting mentions
    "software engineer" somewhere, which made a first-match scan over the body
    label almost the whole catalog `software_engineering`.
    """
    from_title = matched_family_variant(title)
    if from_title:
        return from_title[0]

    haystack = str(text or "").lower()
    if not haystack:
        return "unknown"
    scored = [
        (sum(1 for variant in variants if variant in haystack), family)
        for family, variants in ROLE_FAMILY_EXPANSIONS.items()
    ]
    hits, family = max(scored, key=lambda item: (item[0], -list(ROLE_FAMILY_EXPANSIONS).index(item[1])))
    return family if hits else "unknown"


_STOPWORDS = frozenset({"in", "of", "and", "the", "for"})


def _discriminating_tokens() -> dict[str, set[str]]:
    """Expansion tokens mapped to the families they distinguish.

    A token carried by more than half the families discriminates nothing --
    "engineer" is in most families -- so it is dropped. What
    remains is the vocabulary that actually separates one family from another.
    """
    by_token: dict[str, set[str]] = {}
    for family, variants in ROLE_FAMILY_EXPANSIONS.items():
        for variant in variants:
            for token in variant.split():
                if token in _STOPWORDS:
                    continue
                by_token.setdefault(token, set()).add(family)
    ceiling = len(ROLE_FAMILY_EXPANSIONS) / 2
    return {token: families for token, families in by_token.items() if len(families) <= ceiling}


def families_matching_intent(search_intent: str) -> list[str]:
    """Families the free-text intent names, best first.

    Without this an intent-only search expanded the title gate to every family,
    which admitted essentially the whole catalog and left the intent
    contributing nothing but a small token-overlap bonus. Returns an empty list
    when the intent names no family, so the caller can fall back deliberately.
    """
    tokens = {token for token in re.findall(r"[a-z0-9+#.]+", str(search_intent or "").lower())}
    if not tokens:
        return []
    discriminating = _discriminating_tokens()
    scores: dict[str, int] = {}
    for token in tokens:
        for family in discriminating.get(token, ()):  # type: ignore[arg-type]
            scores[family] = scores.get(family, 0) + 1
    if not scores:
        return []
    best = max(scores.values())
    ordered = [family for family in ROLE_FAMILY_EXPANSIONS if scores.get(family) == best]
    return ordered
