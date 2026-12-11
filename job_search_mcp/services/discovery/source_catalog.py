from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import yaml

from ...config import settings


SHIPPED_CATALOG = Path(__file__).resolve().parents[2] / "data" / "discovery_sources.yml"
SUPPORTED_ATS_PROVIDERS = {"greenhouse", "ashby", "lever", "smartrecruiters", "workday"}


class SourceCatalogError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackedCompany:
    name: str
    enabled: bool
    provider: str
    careers_url: str
    api_url: str
    tags: list[str]
    sponsorship_policy: str
    # Certified Department of Labor filings in `SourceCatalog.sponsorship_period`;
    # None when no filing matched. Display only: never used for scoring or ranking.
    h1b_filings: int | None = None
    perm_filings: int | None = None

    def topical_tags(self) -> set[str]:
        """Tags describing what the company does, minus how it got catalogued."""
        bookkeeping = set(settings.discover_bookkeeping_tags_list)
        return {tag.lower() for tag in self.tags if tag.lower() not in bookkeeping}


@dataclass(frozen=True)
class SourceCatalog:
    version: int
    tracked_companies: list[TrackedCompany]
    catalog_hash: str
    source_path: str
    # Hash of the companies merged in from the `companies` table, "" when none
    # were. Kept apart from `catalog_hash` so that adding one company changes the
    # query cache key without invalidating every cached feed.
    added_companies_hash: str = ""
    # The filing window `h1b_filings` / `perm_filings` count, e.g. "Oct 2025 - Sep 2026".
    sponsorship_period: str = ""

    @property
    def query_hash(self) -> str:
        """Identity of the *effective* catalog, for caching whole search results."""
        if not self.added_companies_hash:
            return self.catalog_hash
        return sha256(f"{self.catalog_hash}|{self.added_companies_hash}".encode("utf-8")).hexdigest()

    def enabled_companies(self) -> list[TrackedCompany]:
        return [company for company in self.tracked_companies if company.enabled]

    def supported_companies(self, tags: list[str] | None = None) -> list[TrackedCompany]:
        """Enabled companies on an ATS this app can read, optionally by tag.

        Tags let a search address a slice of the catalog instead of fanning out
        to every board on it, which is the difference between a few dozen feed
        fetches and three hundred. Bookkeeping tags are ignored on both sides of
        the match: `harvested` sits on 250 of the entries and selects nothing
        meaningful.
        """
        companies = [
            company for company in self.enabled_companies() if company.provider in SUPPORTED_ATS_PROVIDERS
        ]
        wanted = {
            tag.strip().lower()
            for tag in (tags or [])
            if tag.strip() and tag.strip().lower() not in settings.discover_bookkeeping_tags_list
        }
        if not wanted:
            return companies
        return [company for company in companies if wanted & company.topical_tags()] or companies


def _ensure_string_list(value: object, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise SourceCatalogError(f"{field_name} must be a list of non-empty strings.")
    return [item.strip() for item in value]


def _filing_count(raw: dict, key: str, index: int) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SourceCatalogError(f"tracked_companies[{index}].{key} must be a non-negative integer.")
    return value


def _load_company(raw: object, index: int) -> TrackedCompany:
    if not isinstance(raw, dict):
        raise SourceCatalogError(f"tracked_companies[{index}] must be an object.")
    provider = str(raw.get("provider") or "").strip().lower()
    company = TrackedCompany(
        name=str(raw.get("name") or "").strip(),
        enabled=bool(raw.get("enabled", True)),
        provider=provider,
        careers_url=str(raw.get("careers_url") or "").strip(),
        api_url=str(raw.get("api_url") or "").strip(),
        tags=_ensure_string_list(raw.get("tags"), f"tracked_companies[{index}].tags"),
        sponsorship_policy=str(raw.get("sponsorship_policy") or "unknown").strip().lower() or "unknown",
        h1b_filings=_filing_count(raw, "h1b_filings", index),
        perm_filings=_filing_count(raw, "perm_filings", index),
    )
    if not company.name:
        raise SourceCatalogError(f"tracked_companies[{index}].name is required.")
    if not company.careers_url:
        raise SourceCatalogError(f"tracked_companies[{index}].careers_url is required.")
    if not company.provider:
        raise SourceCatalogError(f"tracked_companies[{index}].provider is required.")
    if not company.api_url:
        raise SourceCatalogError(f"tracked_companies[{index}].api_url is required.")
    return company


def select_added_companies(catalog: SourceCatalog, rows: list[dict]) -> list[TrackedCompany]:
    """The `companies` table rows that join `catalog` as extra tracked companies.

    The single rule for what a table row contributes, shared by the search path
    (`merge_company_rows`) and `export_catalog_to_yaml`. A row is skipped when it
    is disabled, has no resolved board (`company_research_record` writes bare
    name-only rows), names a provider this app cannot read, or duplicates an
    ENABLED curated entry by name or api_url -- the curated entry wins. A
    disabled curated entry blocks nothing: the user explicitly added the row.
    """
    taken_names = {c.name.casefold() for c in catalog.tracked_companies if c.enabled}
    taken_urls = {c.api_url for c in catalog.tracked_companies if c.enabled}
    added: list[TrackedCompany] = []
    for row in rows:
        if not row.get("enabled"):
            continue
        name = str(row.get("name") or "").strip()
        provider = str(row.get("provider") or "").strip().lower()
        careers_url = str(row.get("careers_url") or "").strip()
        api_url = str(row.get("api_url") or "").strip()
        if not (name and provider and careers_url and api_url) or provider not in SUPPORTED_ATS_PROVIDERS:
            continue
        if name.casefold() in taken_names or api_url in taken_urls:
            continue
        taken_names.add(name.casefold())
        taken_urls.add(api_url)
        added.append(
            TrackedCompany(
                name=name,
                enabled=True,
                provider=provider,
                careers_url=careers_url,
                api_url=api_url,
                tags=[str(tag) for tag in (row.get("tags") or [])],
                sponsorship_policy=str(row.get("sponsorship_policy") or "unknown").strip().lower() or "unknown",
            )
        )
    return added


def merge_company_rows(catalog: SourceCatalog, rows: list[dict]) -> SourceCatalog:
    """`catalog` plus the table rows `select_added_companies` accepts.

    Returns a new catalog. The loaded one is a shared, cached object and is never
    mutated; with nothing to add it is returned as is.
    """
    added = select_added_companies(catalog, rows)
    if not added:
        return catalog
    fingerprint = json.dumps(
        [[c.name, c.provider, c.careers_url, c.api_url, c.tags, c.sponsorship_policy] for c in added]
    )
    return replace(
        catalog,
        tracked_companies=[*catalog.tracked_companies, *added],
        added_companies_hash=sha256(fingerprint.encode("utf-8")).hexdigest(),
    )


# Parsed catalogs keyed by path and file stamp. A DiscoverRolesService is built
# per request, and each one re-read, parsed and SHA-256'd this 2,500-line file
# -- for `/status` and `/roles` as much as for a search. Keyed on mtime and
# size so an edited catalog is still picked up without a restart.
_CATALOG_CACHE: dict[tuple[str, int, int], SourceCatalog] = {}


def load_source_catalog(path: str | None = None) -> SourceCatalog:
    catalog_path = Path(path) if path else SHIPPED_CATALOG
    if not catalog_path.exists():
        raise SourceCatalogError(f"Discovery source config not found: {catalog_path}")

    stat = catalog_path.stat()
    cache_key = (str(catalog_path), stat.st_mtime_ns, stat.st_size)
    cached = _CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached

    raw_text = catalog_path.read_text(encoding="utf-8")
    try:
        payload = yaml.safe_load(raw_text) or {}
    except Exception as exc:
        raise SourceCatalogError(f"Discovery source config is invalid YAML: {exc}") from exc

    if not isinstance(payload, dict):
        raise SourceCatalogError("Discovery source config must be a mapping.")

    version = payload.get("version")
    if not isinstance(version, int):
        raise SourceCatalogError("Discovery source config must define an integer version.")

    raw_companies = payload.get("tracked_companies")
    if not isinstance(raw_companies, list):
        raise SourceCatalogError("tracked_companies must be a list.")
    companies = [_load_company(item, index) for index, item in enumerate(raw_companies)]

    catalog = SourceCatalog(
        version=version,
        tracked_companies=companies,
        catalog_hash=sha256(raw_text.encode("utf-8")).hexdigest(),
        source_path=str(catalog_path),
        sponsorship_period=str(payload.get("sponsorship_period") or "").strip(),
    )
    if not catalog.supported_companies():
        raise SourceCatalogError("Discovery source config has no enabled supported ATS companies.")
    _CATALOG_CACHE.clear()
    _CATALOG_CACHE[cache_key] = catalog
    return catalog
