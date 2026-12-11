"""Which include-location terms may admit an onsite or hybrid role."""

from __future__ import annotations

from ...config import settings

WORK_MODE_TERMS = frozenset({"remote", "hybrid", "onsite"})


def onsite_include_terms(include_locations: list[str]) -> list[str]:
    """The include terms a role that is not remote has to match.

    A country or remote-scope term ("us", "united states", "americas", ...) says
    where a remote role may be hired from; it names no place to work in, and
    matched against an onsite location it admits every office in the country.
    So when the list names at least one real place, only those places count for
    onsite and hybrid roles. A list of scope terms alone is left as written:
    there is nothing else to hold the role to.
    """
    scope = set(settings.discover_remote_scope_terms_list)
    places = [term for term in include_locations if term not in WORK_MODE_TERMS and term not in scope]
    return places or list(include_locations)
