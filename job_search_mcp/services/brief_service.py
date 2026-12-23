"""The search brief: a versioned, human-editable spec that compiles into search criteria.

Why this exists: the old `DiscoverSearchCriteria` form could not represent "Staff
or above, IC track -- a lateral Senior is a step backward", let alone *why*.
Those criteria were a flat set of dropdown fields with no memory and no room
for a hard rule that a keyword filter cannot express. The brief replaces the
form with YAML the user owns and edits directly: `brief.compile` turns it
into filters a machine can run, and every rejected role can point back at the
clause that rejected it -- the auditable property that is
the whole point of doing this. A brief version is immutable once accepted
(enforced by `job_search_mcp.storage.user_store`, not here); editing always
produces version N+1, never a mutation of N.

The dismissal-to-proposal path exists because personalization done silently is
the thing this design rules out. A repeated
dismissal reason becomes a *proposal* -- diffable, cited, rejectable -- never a
direct write. This module enforces that by construction: the only function in
it that calls `user_store.save_brief` is the explicit-edit path
(`save_new_version` / `accept_proposal`); the dismissal path only ever reaches
`user_store.create_brief_proposal`. See `tests/test_brief_service.py::test_dismissal_flow_never_reaches_save_brief`.

Every model-calling method is session-only, by design: judgment happens in the
user's own Claude session, never on a backend. A `prepare_*` method returns a
`PreparedTask` for the session's own model to answer, and a `record_*` method
validates that answer with `job_search_mcp.llm.session_executor.accept_completion`
and persists it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from ..config import settings
from ..llm.session_executor import PreparedTask, accept_completion, prepare_task
from ..storage import user_store
from ..utils.logger import logger
from .discovery.ats_provider import _WORK_MODE_RE
from .discovery.posting_filters import POSTING_EXCLUSIONS, posting_states
from .discovery.location_scope import onsite_include_terms
from .discovery.role_families import ROLE_FAMILY_EXPANSIONS

# Three or more dismissals citing the *same* stated reason before a brief edit
# is even considered. Matches the existing "suggestions only after repeated
# structured signal" rule, and this check happens in Python,
# before any completion is spent.
PROPOSAL_DISMISSAL_THRESHOLD = 3

# Every field brief.compile.md's response schema declares. The compile path
# treats all of these as required: a brief that "compiles" with several of
# them silently missing would fall back to empty lists everywhere, and an
# empty criteria set matches everything -- the worst failure mode for a
# filter, so it is refused outright rather than tolerated.
_REQUIRED_COMPILE_KEYS = (
    "role_families",
    "seniority",
    "title_positive",
    "title_negative",
    "remote_modes",
    "include_locations",
    "exclude_locations",
    "must_have_keywords",
    "avoid_keywords",
    "hard_filters",
    "scoring_emphasis",
    "research_questions",
    "core_domain",
    "centrality_test",
    "unresolved_tensions",
)

_LIST_COMPILE_KEYS = (
    "role_families",
    "title_positive",
    "title_negative",
    "remote_modes",
    "include_locations",
    "exclude_locations",
    "must_have_keywords",
    "avoid_keywords",
    "hard_filters",
    "scoring_emphasis",
    "research_questions",
    "unresolved_tensions",
)


class BriefError(ValueError):
    """A brief, or a brief.compile response, could not be understood.

    Always names the specific problem (malformed YAML, a response that is not
    a mapping, a missing or mistyped key) so the caller -- a human editing
    YAML, or an agent retrying a completion -- can fix the actual thing that
    is wrong, rather than getting a generic parse failure.
    """


@dataclass(frozen=True)
class CompiledBrief:
    """The machine-usable half of a compiled brief.

    Holds every field `brief.compile.md`'s schema declares. Most of it maps
    onto today's `DiscoverSearchCriteria` (`to_search_criteria_kwargs`),
    hard filters and research questions included (flattened to plain
    strings); scoring emphasis, the domain centrality test and named tensions
    have no home there and stay here instead of being silently dropped. `raw`
    is the untouched parsed payload, so nothing this dataclass does not
    surface explicitly is ever unrecoverable.
    """

    role_families: List[str]
    seniority: str
    title_positive: List[str]
    title_negative: List[str]
    remote_modes: List[str]
    include_locations: List[str]
    exclude_locations: List[str]
    must_have_keywords: List[str]
    avoid_keywords: List[str]
    hard_filters: List[Dict[str, str]]
    scoring_emphasis: List[Dict[str, str]]
    research_questions: List[Dict[str, str]]
    core_domain: str
    centrality_test: str
    unresolved_tensions: List[str]
    raw: Dict[str, Any]
    exclude_postings: List[str] = field(default_factory=list)

    def to_search_criteria_kwargs(self) -> Dict[str, Any]:
        """The subset of compiled fields `DiscoverSearchCriteria` can hold today.

        `hard_filters` and `research_questions` now have a home there and are flattened
        to the plain strings the dataclass expects -- `clause`/`question`
        text only, dropping each entry's `test`/`answerable_from` companion
        field, which has nowhere to go on `DiscoverSearchCriteria` and is not
        needed to run the deterministic checks in `evaluate_hard_filters`
        above (that function reads `compiled.hard_filters` off this dataclass
        directly, not off the criteria object).

        `scoring_emphasis`, `core_domain`, `centrality_test`,
        `unresolved_tensions`, and the `title_positive`/`title_negative`
        fragments stay on `CompiledBrief` and are deliberately NOT pushed onto
        `DiscoverSearchCriteria`: none of them is a field that dataclass has
        room for, and none is dropped as a result -- `raw` and the typed
        attributes above still carry them for any caller that needs them (as
        `evaluate_hard_filters`, `filter_roles` and the triage/brief-compile
        callers already do). This is a deliberate, load-bearing split, not an
        oversight -- see the class docstring.
        """
        return {
            "role_families": list(self.role_families),
            "seniority": self.seniority or "any",
            "remote_modes": list(self.remote_modes),
            "include_locations": list(self.include_locations),
            "exclude_locations": list(self.exclude_locations),
            "must_have_keywords": list(self.must_have_keywords),
            "avoid_keywords": list(self.avoid_keywords),
            "hard_filters": [
                clause for entry in self.hard_filters if (clause := str(entry.get("clause") or "").strip())
            ],
            "research_questions": [
                question
                for entry in self.research_questions
                if (question := str(entry.get("question") or "").strip())
            ],
        }

    def build_search_criteria(self, **overrides: Any):
        """Build the actual `DiscoverSearchCriteria` the ATS path consumes today."""
        from .discover_roles_service import DiscoverSearchCriteria

        kwargs = self.to_search_criteria_kwargs()
        kwargs.update(overrides)
        return DiscoverSearchCriteria(**kwargs)


@dataclass(frozen=True)
class FilterVerdict:
    """The outcome of checking one role against a compiled brief's hard filters.

    `clause` is always populated on a rejection -- "every rejected role cites
    the brief clause that rejected it" is the point of this check, not a side
    effect of it.
    """

    accepted: bool
    clause: Optional[str] = None
    reason: Optional[str] = None


# ---------------------------------------------------------------------------
# YAML parsing
# ---------------------------------------------------------------------------


_BRIEF_KEY_RE = re.compile(r"^[A-Za-z_][\w -]*$")


def _parse_brief_yaml(body_yaml: str) -> Dict[str, Any]:
    if not isinstance(body_yaml, str) or not body_yaml.strip():
        raise BriefError("brief body_yaml is empty")
    try:
        parsed = yaml.safe_load(body_yaml)
    except yaml.YAMLError as exc:
        raise BriefError(f"brief body_yaml is not valid YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BriefError(
            f"brief body_yaml must parse to a mapping, got {type(parsed).__name__}"
        )
    bad_keys = [key for key in parsed if not (isinstance(key, str) and _BRIEF_KEY_RE.match(key))]
    if bad_keys:
        raise BriefError(
            f"brief body_yaml has top-level key(s) that are not plain words: {bad_keys!r}; "
            "it looks like prose or broken YAML, not a brief"
        )
    return parsed


def _available_role_families() -> str:
    return ", ".join(sorted(ROLE_FAMILY_EXPANSIONS.keys()))


# ---------------------------------------------------------------------------
# Compiled-payload validation
# ---------------------------------------------------------------------------


def _compiled_brief_from_payload(payload: Any, *, require_exclusions: bool = False) -> CompiledBrief:
    """`require_exclusions` is set for a fresh compile answer. Briefs stored before
    `exclude_postings` existed lack the key and still load, with no exclusions."""
    if not isinstance(payload, dict):
        raise BriefError(
            f"brief.compile response must be a JSON object, got {type(payload).__name__}"
        )
    if require_exclusions and "exclude_postings" not in payload:
        raise BriefError(
            "brief.compile response is missing required key(s): exclude_postings "
            "(use [] when the brief excludes no kind of posting)"
        )

    missing = [key for key in _REQUIRED_COMPILE_KEYS if key not in payload]
    if missing:
        raise BriefError(
            "brief.compile response is missing required key(s): " + ", ".join(missing)
        )

    wrong_type = [key for key in _LIST_COMPILE_KEYS if not isinstance(payload.get(key), list)]
    if wrong_type:
        raise BriefError(
            "brief.compile response fields must be lists, got a non-list value for: "
            + ", ".join(wrong_type)
        )

    exclude_postings = payload.get("exclude_postings") or []
    if not isinstance(exclude_postings, list):
        raise BriefError("brief.compile response field exclude_postings must be a list")
    unknown = [str(name) for name in exclude_postings if str(name).strip().lower() not in POSTING_EXCLUSIONS]
    if unknown:
        raise BriefError(
            f"exclude_postings has unknown name(s) {unknown}; allowed: {', '.join(POSTING_EXCLUSIONS)}"
        )

    seniority = str(payload.get("seniority") or "any").strip().lower()
    core_domain = str(payload.get("core_domain") or "").strip()
    centrality_test = str(payload.get("centrality_test") or "").strip()

    return CompiledBrief(
        role_families=[str(item) for item in payload["role_families"]],
        seniority=seniority,
        title_positive=[str(item).strip().lower() for item in payload["title_positive"] if str(item).strip()],
        title_negative=[str(item).strip().lower() for item in payload["title_negative"] if str(item).strip()],
        remote_modes=[str(item).strip().lower() for item in payload["remote_modes"] if str(item).strip()],
        include_locations=[str(item).strip() for item in payload["include_locations"] if str(item).strip()],
        exclude_locations=[str(item).strip() for item in payload["exclude_locations"] if str(item).strip()],
        must_have_keywords=[str(item).strip() for item in payload["must_have_keywords"] if str(item).strip()],
        avoid_keywords=[str(item).strip() for item in payload["avoid_keywords"] if str(item).strip()],
        hard_filters=[item for item in payload["hard_filters"] if isinstance(item, dict)],
        scoring_emphasis=[item for item in payload["scoring_emphasis"] if isinstance(item, dict)],
        research_questions=[item for item in payload["research_questions"] if isinstance(item, dict)],
        core_domain=core_domain,
        centrality_test=centrality_test,
        unresolved_tensions=[str(item) for item in payload["unresolved_tensions"]],
        raw=payload,
        exclude_postings=list(dict.fromkeys(str(name).strip().lower() for name in exclude_postings)),
    )


# ---------------------------------------------------------------------------
# Hard-filter evaluation -- the deterministic slice of a compiled brief
# ---------------------------------------------------------------------------

# A hard filter's "test" (e.g. "reject roles below Staff level") is prose --
# there is no interpreter for it. What *is* checkable deterministically from
# the compiled criteria is exactly the list: title fragments, seniority,
# locations, remote modes, must/avoid keywords. Each check below runs one of
# those; on a hit it looks for a hard_filters entry whose clause text plausibly
# names the same criterion (by keyword match) and cites that verbatim, falling
# back to a clause synthesized from the compiled field itself when no entry
# matches closely enough. Either way the citation is real: it names the
# specific brief-derived rule that rejected the role, never a bare "no".
_SENIORITY_ORDER = {
    "junior": 0,
    "mid": 1,
    "senior": 2,
    "staff": 3,
    "principal": 4,
    "manager": 5,
    "director": 6,
}

# Checked in this order (most senior/specific pattern first) so a title like
# "Senior Manager, Platform" reads as management, not merely senior.
_SENIORITY_TITLE_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("director", re.compile(r"\b(director|head of|vp|vice president)\b", re.IGNORECASE)),
    ("manager", re.compile(r"\b(manager|mgr)\b", re.IGNORECASE)),
    ("principal", re.compile(r"\b(principal|distinguished)\b", re.IGNORECASE)),
    ("staff", re.compile(r"\bstaff\b", re.IGNORECASE)),
    ("senior", re.compile(r"\b(senior|sr\.?|lead)\b", re.IGNORECASE)),
    ("mid", re.compile(r"\bmid(-level)?\b", re.IGNORECASE)),
    ("junior", re.compile(r"\b(junior|entry[- ]level|associate|intern)\b", re.IGNORECASE)),
]

_REMOTE_ALIASES = {"remote", "fully_remote", "fully-remote", "distributed"}

# Location fragments and posting location lines are written with different
# separators for the same place: brief.compile.md rule 7 asks the compiler for
# literal posting text ("austin"), but a prompt is an instruction to a model,
# not a guarantee, and a slug ("austin-tx") will reach this function sooner or
# later. Collapsing `-`, `,`, `.` and whitespace runs to a single space on both
# sides means a separator difference alone can no longer defeat a match:
# "austin-tx" matches "Austin, TX", and "austin-metro" matches "Austin Metro".
#
# This is deliberately only separator normalisation, not geography. "austin-metro"
# still does not match "Round Rock, TX", and "tx" still does not match
# "Austin" -- resolving a metro name to the cities inside it needs a
# gazetteer, and guessing at it here would invent acceptances the brief never
# stated. That case is rule 8's job in the compiler, not this function's.
_LOCATION_SEPARATORS = re.compile(r"[\s,.\-_/]+")


def _normalise_location(value: Any) -> str:
    """Lowercase `value` and reduce every separator run to a single space."""
    return _LOCATION_SEPARATORS.sub(" ", str(value or "").lower()).strip()


# --- Remote roles located abroad -------------------------------------------
# A remote posting still names where the employer can hire. "Romania (Remote)"
# must not satisfy a brief whose places are all in the US. This function never
# invents a rejection, though: a segment counts as foreign only if it names a
# place on the lists below, so a place nobody listed is kept.
_US_STATE_NAMES = (
    "alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|georgia|hawaii|idaho|"
    "illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
    "mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|new mexico|new york|north carolina|"
    "north dakota|ohio|oklahoma|oregon|pennsylvania|rhode island|south carolina|south dakota|tennessee|texas|"
    "utah|vermont|virginia|washington|west virginia|wisconsin|wyoming|district of columbia"
)
_US_STATE_CODES = frozenset(
    "al ak az ar ca co ct de fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok "
    "or pa ri sc sd tn tx ut vt va wa wv wi wy dc".split()
)
# Countries and regions are kept apart from cities: a code ("CA", "IN", "DE")
# beside a country name is that country's code, not a US state.
_FOREIGN_COUNTRIES = (
    "canada|mexico|brazil|argentina|colombia|chile|peru|uk|united kingdom|england|scotland|wales|ireland|germany|"
    "france|spain|portugal|italy|netherlands|belgium|poland|romania|bulgaria|ukraine|czechia|czech republic|"
    "hungary|greece|turkey|sweden|norway|denmark|finland|switzerland|austria|estonia|latvia|lithuania|serbia|"
    "croatia|india|pakistan|bangladesh|sri lanka|china|japan|south korea|korea|singapore|philippines|vietnam|"
    "indonesia|malaysia|thailand|taiwan|hong kong|australia|new zealand|israel|uae|united arab emirates|"
    "saudi arabia|egypt|nigeria|kenya|south africa|ghana|morocco|emea|apac|latam|latin america|south america|"
    "europe|eu|european union|dach|nordics|anz|asia|africa|middle east|oceania|"
    # Southeast and eastern Europe, the Caucasus and Central Asia, small states.
    # Left out on purpose because they are also US places: georgia, jersey,
    # lebanon, jordan, panama (city), and the like.
    "albania|kosovo|moldova|montenegro|slovenia|slovakia|bosnia|bosnia and herzegovina|bosnia & herzegovina|"
    "north macedonia|macedonia|armenia|malta|türkiye|turkiye|cyprus|luxembourg|iceland|belarus|kazakhstan|"
    "uzbekistan|azerbaijan|kyrgyzstan|russia|liechtenstein|monaco|andorra|"
    # Elsewhere.
    "costa rica|ecuador|uruguay|paraguay|bolivia|venezuela|guatemala|dominican republic|el salvador|honduras|"
    "qatar|kuwait|bahrain|oman|iraq|iran|tunisia|algeria|ethiopia|tanzania|uganda|rwanda|senegal|cameroon|"
    "nepal|mongolia|cambodia|myanmar|afghanistan"
)
_FOREIGN_CITIES = (
    "london|dublin|paris|berlin|munich|amsterdam|madrid|barcelona|lisbon|warsaw|krakow|bucharest|prague|vienna|"
    "stockholm|copenhagen|zurich|toronto|vancouver|montreal|ottawa|calgary|bangalore|bengaluru|mumbai|delhi|"
    "hyderabad|pune|chennai|sydney|melbourne|tokyo|seoul|tel aviv|dubai|sao paulo|mexico city|buenos aires|"
    "manila|jakarta|kuala lumpur|bangkok|hanoi|lagos|nairobi|cairo|cape town|johannesburg"
)


def _word_regex(pipe_separated: str) -> "re.Pattern[str]":
    return re.compile(r"\b(?:" + "|".join(re.escape(n) for n in pipe_separated.split("|")) + r")\b")


_US_STATE_RE = _word_regex(_US_STATE_NAMES)
_FOREIGN_COUNTRY_RE = _word_regex(_FOREIGN_COUNTRIES)
_FOREIGN_CITY_RE = _word_regex(_FOREIGN_CITIES)
_US_CODE_RE = re.compile(r",\s*([a-z]{2})\b")
# "Latin America" / "South America" are not the US.
_US_AMERICA_RE = re.compile(r"(?<!latin )(?<!south )\bamericas?\b|\bamer\b")
_LOCATION_SEGMENTS = re.compile(r"[;|]")


def _remote_scope_terms_regex() -> "re.Pattern[str]":
    """US-or-anywhere scope words, from `settings.discover_remote_scope_terms`
    (the list the ATS include-location gate already uses), word-bounded."""
    terms = settings.discover_remote_scope_terms_list
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)") if terms else re.compile(r"(?!)")


def _foreign_remote_segments(location: str, included_keys: List[str]) -> List[str]:
    """Segments of a remote role's location that name only places outside the brief.

    Returns the foreign segments when *every* segment left after stripping
    work-mode words is foreign, else []. A segment is fine when it contains an
    included place, carries a US marker, or names no listed foreign place.
    """
    segments = []
    for raw in _LOCATION_SEGMENTS.split(location):
        text = re.sub(r"\s+", " ", _WORK_MODE_RE.sub(" ", raw.lower())).strip(" ,-/()[]:.")
        if text:
            segments.append(text)
    scope_re = _remote_scope_terms_regex()
    foreign: List[str] = []
    for text in segments:
        key = _normalise_location(text)
        if any(inc in key for inc in included_keys):
            return []
        has_country = bool(_FOREIGN_COUNTRY_RE.search(text))
        has_city = bool(_FOREIGN_CITY_RE.search(text))
        if _US_STATE_RE.search(text) or _US_AMERICA_RE.search(text) or scope_re.search(text):
            return []
        code = _US_CODE_RE.search(text)
        if code and code.group(1) in _US_STATE_CODES and not has_country:
            return []
        if has_country or has_city:
            foreign.append(text)
        else:
            return []
    return foreign


def _infer_title_seniority(title: str) -> Optional[str]:
    for band, pattern in _SENIORITY_TITLE_PATTERNS:
        if pattern.search(title or ""):
            return band
    return None


def _find_clause(compiled: CompiledBrief, keywords: Iterable[str], fallback: str) -> str:
    lowered_keywords = [str(kw).lower() for kw in keywords if str(kw).strip()]
    # Keywords are in priority order: the most specific one that any clause
    # contains wins, so a generic word ("location", "domain") cannot let an
    # earlier, unrelated clause shadow the one this check really enforces.
    for kw in lowered_keywords:
        for entry in compiled.hard_filters:
            clause = str(entry.get("clause") or "").strip()
            if clause and kw in clause.lower():
                return clause
    return fallback


def stated_exclusions(compiled: CompiledBrief, title: str, body: str) -> List[str]:
    """Names of the brief's `exclude_postings` that the posting's own text states."""
    return [name for name in compiled.exclude_postings if posting_states(name, title, body)]


def evaluate_hard_filters(
    compiled: CompiledBrief, role: Dict[str, Any], *, require_location: bool = False
) -> FilterVerdict:
    """Check one role dict against a compiled brief's deterministic hard filters.

    `role` follows the shape `ATSAPIProvider` produces (see
    `job_search_mcp/services/discover_roles_service.py`): `job_title`, `company`,
    `location`, `remote_mode`, `raw_text`. Only the fields present are
    checked -- a missing field is treated as "no evidence either way", never as
    a failure, since this function must never invent a rejection the brief
    cannot support.

    Checks run in this order and stop at the first failure: title_negative,
    seniority floor, title_positive, remote mode, locations, avoid/must-have
    keywords. Returns `FilterVerdict(accepted=True)` only if every applicable
    check passes.

    Locations: an onsite/hybrid role must contain one of `include_locations`.
    A remote role passes that list unchecked unless the list names a specific
    place (not only "remote") and every ";"/"|"-separated segment of the role's
    location (work-mode words stripped, empty ones dropped) names a recognised
    foreign country, region or city -- "Romania (Remote)" and "Remote; EMEA" are
    rejected against a US brief. A segment with an included place or a US marker
    (state, "US", "Americas", "Worldwide"...), or naming no listed foreign place,
    keeps the role: an unknown location is never grounds for a rejection.

    Seniority floor is deliberately checked *before* title_positive. A brief
    that sets `level.floor: staff` compiles to both `seniority: staff` and
    title_positive fragments like `["staff", "principal", "lead"]" -- two
    independent signals for the same clause. A title like "Senior Backend
    Engineer" contains none of those fragments, so if title_positive ran
    first it would reject the role too, and the ordinal seniority-band
    comparison below would never actually run for that role -- the ranking
    logic would be dead code, exercised by nothing. Running seniority first
    means a below-floor title is caught by the mechanism actually built to
    catch it, not by a coincidental absence of a literal fragment.

    Remote mode stays *before* the location checks, deliberately. Reordering
    them would not change a single verdict: both are and-ed, so an onsite role
    outside the brief's allowed modes is rejected either way -- only the cited
    clause would differ. For the location allowance to actually admit such a
    role, the location clause would have to override the mode set and grant a
    mode the brief's `remote_modes` excludes. That inverts the gate: a brief
    that really does mean remote-only, while naming places for its hybrid
    preference, would start surfacing onsite roles the candidate said no to --
    a worse defect in the opposite direction. The mode set is a legitimate hard
    gate; a `remote_modes` that contradicts the brief's own `onsite_ok` is a
    compiler bug, and brief.compile.md rules 7 and 8 are where it is fixed.
    """
    title = str(role.get("job_title") or role.get("title") or "")
    title_lower = title.lower()
    body_text = str(role.get("raw_text") or role.get("description") or "")
    haystack = f"{title} {body_text}".lower()

    for fragment in compiled.title_negative:
        if fragment and fragment in title_lower:
            clause = _find_clause(
                compiled, [fragment, "ladder", "management", "title"], f"title excludes '{fragment}'"
            )
            return FilterVerdict(False, clause, f"title '{title}' matches excluded fragment '{fragment}'")

    if compiled.seniority and compiled.seniority != "any":
        required_rank = _SENIORITY_ORDER.get(compiled.seniority)
        inferred_band = _infer_title_seniority(title)
        inferred_rank = _SENIORITY_ORDER.get(inferred_band) if inferred_band else None
        if required_rank is not None and inferred_rank is not None and inferred_rank < required_rank:
            clause = _find_clause(
                compiled, ["seniority", "level", compiled.seniority], f"seniority floor: {compiled.seniority}"
            )
            return FilterVerdict(
                False,
                clause,
                f"inferred seniority '{inferred_band}' from the title is below the required floor '{compiled.seniority}'",
            )

    if compiled.title_positive:
        if not any(fragment in title_lower for fragment in compiled.title_positive):
            clause = _find_clause(
                compiled,
                ["title", "level", "ladder", "seniority"],
                f"title must contain one of {compiled.title_positive}",
            )
            return FilterVerdict(
                False, clause, f"title '{title}' matches none of the required fragments {compiled.title_positive}"
            )

    remote_mode = str(role.get("remote_mode") or "").strip().lower()
    # "unknown" is what the ATS pipeline emits when it could not tell: no
    # evidence either way, so it must not be tested against the allowed set.
    if remote_mode == "unknown":
        remote_mode = ""
    if compiled.remote_modes and remote_mode:
        allowed = set(compiled.remote_modes)
        if remote_mode not in allowed:
            clause = _find_clause(
                compiled, ["remote", "location"], f"remote mode must be one of {sorted(allowed)}"
            )
            return FilterVerdict(False, clause, f"remote mode '{remote_mode}' is not in {sorted(allowed)}")

    location = str(role.get("location") or "").strip().lower()
    # Both sides are separator-normalised before comparing (see
    # `_normalise_location`); the un-normalised `location` is kept for the
    # human-readable reason text.
    location_key = _normalise_location(location)
    is_remote = remote_mode in _REMOTE_ALIASES
    if compiled.exclude_locations and location_key:
        # Exclusions are normalised too: a missed exclusion is the more
        # dangerous direction -- it surfaces a role in a place the user ruled
        # out, rather than merely hiding one.
        for excluded in compiled.exclude_locations:
            excluded_key = _normalise_location(excluded)
            if excluded_key and excluded_key in location_key:
                clause = _find_clause(
                    compiled, ["exclude", excluded.lower(), "location"], f"location excludes '{excluded}'"
                )
                return FilterVerdict(False, clause, f"location '{location}' matches excluded location '{excluded}'")
    included_keys = [k for k in (_normalise_location(i) for i in compiled.include_locations) if k]
    # Boards often mark a role onsite or hybrid while its location also lists
    # "Remote" ("New York; Remote - US"). When the brief takes remote work, that
    # role is open to the candidate, so the remote rules below apply to it.
    if re.search(r"\bremote\b", location_key) and "remote" in {*included_keys, *compiled.remote_modes}:
        is_remote = True
    if require_location and included_keys and not location_key and not is_remote:
        # Final check only: the search is done, so a blank location is one that
        # could not be resolved (Workday lists "4 Locations" and nothing else, and
        # the detail fetch is budgeted). It cannot be shown to meet the brief's places.
        clause = _find_clause(
            compiled, ["include", "onsite", "location"], f"location must be one of {compiled.include_locations}"
        )
        return FilterVerdict(
            False, clause, f"location could not be resolved, so none of {compiled.include_locations} is confirmed"
        )
    if included_keys and location_key and not is_remote:
        # Country and remote-scope terms admit only remote roles; see location_scope.
        if not any(included_key in location_key for included_key in onsite_include_terms(included_keys)):
            clause = _find_clause(
                compiled, ["include", "onsite", "location"], f"location must be one of {compiled.include_locations}"
            )
            return FilterVerdict(
                False, clause, f"location '{location}' matches none of {compiled.include_locations}"
            )
    if included_keys and is_remote and location_key:
        # Work-mode words ("remote") are not places; a brief naming only those
        # has no place to hold a remote role to.
        places = [k for k in (_normalise_location(_WORK_MODE_RE.sub(" ", i)) for i in included_keys) if k]
        foreign = _foreign_remote_segments(location, places) if places else []
        if foreign:
            clause = _find_clause(
                compiled, ["include", "location", "remote"], f"location must be one of {compiled.include_locations}"
            )
            return FilterVerdict(
                False,
                clause,
                f"remote role located outside the brief's places: '{location}' names only {foreign}, "
                f"none of {compiled.include_locations}",
            )

    stated = stated_exclusions(compiled, title, body_text)
    if stated:
        label = POSTING_EXCLUSIONS[stated[0]].label
        clause = _find_clause(compiled, [stated[0], label], f"brief excludes postings that require {label}")
        return FilterVerdict(False, clause, f"the posting states {label}")

    for keyword in compiled.avoid_keywords:
        if keyword.lower() in haystack:
            clause = _find_clause(compiled, [keyword.lower(), "avoid"], f"avoid keyword '{keyword}'")
            return FilterVerdict(False, clause, f"posting contains the avoided keyword '{keyword}'")

    if compiled.must_have_keywords:
        if not any(keyword.lower() in haystack for keyword in compiled.must_have_keywords):
            clause = _find_clause(
                compiled, ["must", "core", "domain"], f"must include one of {compiled.must_have_keywords}"
            )
            return FilterVerdict(
                False, clause, f"posting matches none of the required keywords {compiled.must_have_keywords}"
            )

    return FilterVerdict(True)


def filter_roles(compiled: CompiledBrief, roles: Iterable[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """Partition roles into accepted / rejected, citing the clause for every rejection.

    This is the final check, so a role whose location is still unknown does not
    pass a brief that names places (see `evaluate_hard_filters`)."""
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for role in roles:
        verdict = evaluate_hard_filters(compiled, role, require_location=True)
        if verdict.accepted:
            accepted.append(role)
        else:
            rejected.append({"role": role, "clause": verdict.clause, "reason": verdict.reason})
    return {"accepted": accepted, "rejected": rejected}


# ---------------------------------------------------------------------------
# Dismissal grouping -- the threshold check that runs before any model call
# ---------------------------------------------------------------------------


def _dismissal_reason(dismissal: Dict[str, Any]) -> str:
    # Dismissal records are produced by whichever caller collects feedback
    # (the MCP `dismiss` tool); this module does not own that shape, so
    # it accepts the plausible key names rather than assuming one.
    return str(dismissal.get("reason") or dismissal.get("dismiss_reason") or dismissal.get("feedback_reason") or "").strip()


def _format_dismissals(dismissals: Iterable[Dict[str, Any]]) -> str:
    lines = []
    for item in dismissals:
        company = item.get("company") or "Unknown company"
        title = item.get("title") or item.get("job_title") or "Unknown title"
        reason = _dismissal_reason(item)
        when = item.get("dismissed_at") or item.get("created_at") or ""
        comment = str(item.get("comment") or "").strip()
        line = f"- {company} — {title}: \"{reason}\""
        if when:
            line += f" ({when})"
        if comment:
            line += f" -- {comment}"
        lines.append(line)
    return "\n".join(lines)


def _qualifying_reason(
    dismissals: Iterable[Dict[str, Any]],
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """The dismissal reason with >= PROPOSAL_DISMISSAL_THRESHOLD citations, if any.

    Grouping is by normalized (stripped, lowercased) reason text. Returns the
    largest qualifying group, ties broken by reason text, so this is
    deterministic; returns None when nothing clears the threshold, which is
    the caller's signal to make no model call at all.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in dismissals:
        reason = _dismissal_reason(item)
        key = reason.lower()
        if not key:
            continue
        groups.setdefault(key, []).append(item)

    qualifying = [(key, items) for key, items in groups.items() if len(items) >= PROPOSAL_DISMISSAL_THRESHOLD]
    if not qualifying:
        return None
    qualifying.sort(key=lambda pair: (-len(pair[1]), pair[0]))
    return qualifying[0]


# ---------------------------------------------------------------------------
# BriefService
# ---------------------------------------------------------------------------


class BriefService:
    """Compile, version, and propose edits to a user's search brief.

    Construction mirrors `StrategyBriefService`
    (`job_search_mcp/services/strategy_brief_service.py`): one `llm_service`
    dependency, injected rather than constructed here, so tests can pass a
    stub that never touches a provider or the network.
    """

    # -- Versioning: the only paths that call user_store.save_brief ---------

    def save_new_version(self, user_id: int, body_yaml: str) -> Dict[str, Any]:
        """Create a new, unaccepted brief version from user-authored YAML.

        This is "an explicit user edit" in the sense that
        a human wrote or approved this exact YAML. Validates the YAML first so
        a typo fails loudly here rather than compiling silently into empty
        criteria later.
        """
        _parse_brief_yaml(body_yaml)
        return user_store.save_brief(user_id, body_yaml)

    def accept_version(self, user_id: int, version: int) -> Dict[str, Any]:
        return user_store.accept_brief(user_id, version)

    def get_active_brief(self, user_id: int) -> Optional[Dict[str, Any]]:
        return user_store.get_active_brief(user_id)

    def get_active_compiled(self, user_id: int) -> Optional[CompiledBrief]:
        """The accepted brief's compiled form, or None if there is no usable one.

        Reads `derived_criteria`, which `record_compiled_brief` already
        persisted, so a sweep can enforce the brief's hard filters without
        paying for a compile on every search.

        Returns None rather than raising when a brief exists but was never
        compiled (accepted before the compile step, or compiled to something
        unreadable): a search must still run, it just cannot filter on clauses
        nobody has turned into rules yet.
        """
        brief = user_store.get_active_brief(user_id)
        if not brief:
            return None
        derived = brief.get("derived_criteria")
        if not isinstance(derived, dict) or not derived:
            return None
        try:
            return _compiled_brief_from_payload(derived)
        except Exception as exc:
            logger.warning(f"Active brief v{brief.get('version')} has uncompilable criteria: {exc}")
            return None

    def get_brief_version(self, user_id: int, version: int) -> Optional[Dict[str, Any]]:
        return user_store.get_brief_version(user_id, version)

    def list_brief_versions(self, user_id: int) -> List[Dict[str, Any]]:
        return user_store.list_brief_versions(user_id)

    # -- Compilation ----------------------------------------------------

    def prepare_compile_brief(self, body_yaml: str) -> PreparedTask:
        """Session compile, phase 1: render the prompt for the session's own model."""
        _parse_brief_yaml(body_yaml)
        return prepare_task(
            "brief.compile",
            brief_yaml=body_yaml,
            role_families=_available_role_families(),
            posting_exclusions=", ".join(POSTING_EXCLUSIONS),
        )

    def record_compiled_brief(
        self, prepare_token: str, completion: str, *, user_id: int, version: int
    ) -> Dict[str, Any]:
        """Session compile, phase 2: validate the session's answer and persist it.

        Persists onto the *existing* unaccepted brief version named by
        `version` (via `user_store.set_brief_criteria`, which itself refuses
        to touch an already-accepted version) -- it does not create a new
        version. Creating the version is `save_new_version`'s job, called
        first with the same `body_yaml` that produced this completion.
        """
        payload = accept_completion(prepare_token, completion)
        compiled = _compiled_brief_from_payload(payload, require_exclusions=True)
        updated = user_store.set_brief_criteria(user_id, version, compiled.raw)
        return {"brief": updated, "compiled": compiled}

    # -- Proposals: the only paths that call user_store.create_brief_proposal --

    def prepare_propose_brief_edit(
        self, body_yaml: str, dismissals: List[Dict[str, Any]]
    ) -> Optional[PreparedTask]:
        """Session dismissal-to-proposal, phase 1. None below the threshold -- no prompt is even rendered."""
        match = _qualifying_reason(dismissals)
        if match is None:
            return None
        _reason, matched = match
        return prepare_task(
            "brief.propose_diff",
            brief_yaml=body_yaml,
            dismissals=_format_dismissals(matched),
        )

    def record_brief_edit_proposal(
        self, prepare_token: str, completion: str, *, user_id: int, brief_id: int
    ) -> Optional[Dict[str, Any]]:
        """Session dismissal-to-proposal, phase 2. Only ever writes a proposal row, never the brief."""
        payload = accept_completion(prepare_token, completion)
        return self._maybe_store_proposal(user_id, brief_id, payload)

    def _maybe_store_proposal(
        self, user_id: int, brief_id: int, payload: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(payload, dict):
            raise BriefError(f"brief.propose_diff response must be a JSON object, got {type(payload).__name__}")
        if not payload.get("has_proposal"):
            return None
        diff_yaml = payload.get("diff_yaml")
        if not diff_yaml or not str(diff_yaml).strip():
            raise BriefError("brief.propose_diff response has has_proposal=true but no diff_yaml")
        return user_store.create_brief_proposal(
            user_id=user_id,
            brief_id=brief_id,
            diff_yaml=str(diff_yaml),
            rationale=str(payload.get("rationale") or ""),
            evidence=payload.get("evidence") or [],
        )

    # -- Turning an accepted proposal into a new version ---------------------

    def accept_proposal(self, user_id: int, proposal_id: int, merged_body_yaml: str) -> Dict[str, Any]:
        """The only place a `brief_edit_proposal` turns into a new brief version.

        Two steps, both explicit and both already user-approved by the time
        this is called: mark the proposal accepted, then create version N+1
        with the merged YAML the user reviewed. Version N is never touched --
        `save_new_version` (via `user_store.save_brief`) only ever appends.
        """
        decided = user_store.decide_brief_proposal(proposal_id, "accepted")
        new_version = self.save_new_version(user_id, merged_body_yaml)
        return {"proposal": decided, "brief": new_version}

    def reject_proposal(self, proposal_id: int) -> Dict[str, Any]:
        return user_store.decide_brief_proposal(proposal_id, "rejected")

    def list_brief_proposals(self, user_id: int, status: Optional[str] = None) -> List[Dict[str, Any]]:
        return user_store.list_brief_proposals(user_id, status=status)
