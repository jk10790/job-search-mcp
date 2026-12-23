# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas>=2", "openpyxl>=3.1", "PyYAML"]
# ///
"""Derive sponsorship_policy for catalog companies from DOL disclosure data.

An employer is marked 'yes' when Department of Labor filings show either at
least 2 certified PERM (green card) filings or at least 3 certified H-1B LCAs.
The H-1B route matters most: a hard requirement is an H-1B transfer, with the
green card a bonus, so heavy H-1B filers must never be marked 'no'. Anything
below those thresholds stays 'unknown'; this script never writes 'no'. With
--apply it also writes h1b_filings / perm_filings for every catalog company that
matched at least one filing, for display in the fit report.

Download the spreadsheets from the Office of Foreign Labor Certification
performance-data page (they are large, and the URLs change every quarter, so
they are not hardcoded here):

    PERM_Disclosure_Data_FY20XX.xlsx    green card filings
    LCA_Disclosure_Data_FY20XX_Qx.xlsx  H-1B filings

    uv run scripts/build_sponsors.py --perm PERM_Disclosure_Data_FY2025.xlsx \
        --lca LCA_Disclosure_Data_FY2025_Q3.xlsx --apply

Without --apply this reports what it would change and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml


# Corporate suffixes and filler that differ between DOL's legal names and the
# short names used in the catalog ("STRIPE, INC." vs "Stripe").
SUFFIX = re.compile(
    r"\b(inc|incorporated|llc|l\.l\.c|corp|corporation|ltd|limited|co|"
    r"company|plc|lp|llp|holdings|group|technologies|technology|labs|"
    r"software|systems|solutions|services|usa|us|america)\b\.?",
    re.IGNORECASE,
)

# Certified filings per employer needed before calling them a sponsor.
PERM_THRESHOLD = 2
LCA_THRESHOLD = 3


def normalize(name: object) -> str:
    text = str(name).lower()
    text = re.sub(r"[.,&']", " ", text)
    text = SUFFIX.sub(" ", text)
    return re.sub(r"[^a-z0-9]", "", text)


def name_variants(name: object) -> list[str]:
    """Forms a catalog entry might match on.

    Harvested entries are named after their ATS board token, which sometimes
    carries a disambiguating digit ("addepar1") that the DOL legal name has no
    equivalent for.
    """
    base = normalize(name)
    return [variant for variant in dict.fromkeys([base, re.sub(r"\d+$", "", base)]) if variant]


# The employer column is named differently across years: FY2024 and earlier use
# EMPLOYER_NAME, the FY2025 layout uses EMP_BUSINESS_NAME.
EMPLOYER_COLUMNS = ("EMPLOYER_NAME", "EMP_BUSINESS_NAME", "EMPLOYER_LEGAL_BUSINESS_NAME")


def read_counts(paths: list[str], label: str) -> Counter:
    counts: Counter = Counter()
    for path in paths:
        print(f"reading {label}: {path} ...", file=sys.stderr)
        frame = pd.read_excel(
            path,
            usecols=lambda column: str(column).upper() in EMPLOYER_COLUMNS
            or "CASE_STATUS" in str(column).upper()
            or str(column).upper() == "VISA_CLASS",
        )
        columns = {str(column).upper(): column for column in frame.columns}
        employer = next((columns[name] for name in EMPLOYER_COLUMNS if name in columns), None)
        if not employer:
            print(f"  no employer column in {path} (looked for {', '.join(EMPLOYER_COLUMNS)}), skipping", file=sys.stderr)
            continue
        status = columns.get("CASE_STATUS")
        if status:
            # Denied and withdrawn filings say nothing about willingness to sponsor.
            frame = frame[frame[status].astype(str).str.upper().str.contains("CERTIFIED", na=False)]
        visa = columns.get("VISA_CLASS")
        if visa:
            # LCA files also hold E-3 and H-1B1 rows, which are not H-1B transfers.
            frame = frame[frame[visa].astype(str).str.strip().str.upper() == "H-1B"]
        counts.update(normalize(value) for value in frame[employer].dropna())
    counts.pop("", None)
    return counts


def classify(perm_count: int, lca_count: int) -> tuple[str, str]:
    """Map filing volumes onto a sponsorship_policy value, with a reason."""
    if perm_count >= PERM_THRESHOLD:
        return "yes", f"{perm_count} certified PERM filings"
    if lca_count >= LCA_THRESHOLD:
        return "yes", f"{lca_count} certified H-1B filings"
    return "unknown", "insufficient filing history"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--perm", nargs="+", required=True, help="PERM disclosure spreadsheet(s)")
    parser.add_argument("--lca", nargs="*", default=[], help="LCA (H-1B) disclosure spreadsheet(s)")
    parser.add_argument("--catalog", default="job_search_mcp/data/discovery_sources.yml")
    parser.add_argument("--sponsors-out", default="sponsors.json")
    parser.add_argument("--apply", action="store_true", help="write sponsorship_policy and filing counts back into the catalog")
    args = parser.parse_args()

    perm_counts = read_counts(args.perm, "PERM")
    lca_counts = read_counts(args.lca, "LCA") if args.lca else Counter()

    sponsors = {
        key: {"perm": perm_counts.get(key, 0), "lca": lca_counts.get(key, 0)}
        for key in set(perm_counts) | set(lca_counts)
        if perm_counts.get(key, 0) >= PERM_THRESHOLD or lca_counts.get(key, 0) >= LCA_THRESHOLD
    }
    sponsors_path = Path(args.sponsors_out)
    sponsors_path.parent.mkdir(parents=True, exist_ok=True)
    sponsors_path.write_text(json.dumps(sponsors, indent=0, sort_keys=True), encoding="utf-8")
    print(f"wrote {sponsors_path} — {len(sponsors)} employers", file=sys.stderr)

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        print(f"catalog {catalog_path} not found; sponsors file written, nothing to apply", file=sys.stderr)
        return 0

    raw = catalog_path.read_text(encoding="utf-8")
    catalog = yaml.safe_load(raw) or {}
    companies = catalog.get("tracked_companies") or []

    changes: list[tuple[str, str, str, str]] = []
    count_updates = 0
    for company in companies:
        variants = name_variants(company.get("name"))
        perm = max((perm_counts.get(variant, 0) for variant in variants), default=0)
        lca = max((lca_counts.get(variant, 0) for variant in variants), default=0)
        policy, reason = classify(perm, lca)
        current = str(company.get("sponsorship_policy") or "unknown")
        # Only fill genuine gaps; a hand-set value reflects knowledge this
        # dataset does not have (a recruiter conversation, a past application).
        if policy != "unknown" and current == "unknown":
            changes.append((str(company.get("name")), current, policy, reason))
            company["sponsorship_policy"] = policy
        if (perm or lca) and (company.get("h1b_filings"), company.get("perm_filings")) != (lca, perm):
            company["h1b_filings"], company["perm_filings"] = lca, perm
            count_updates += 1

    if not changes and not count_updates:
        print("no catalog companies matched with enough filing history", file=sys.stderr)
        return 0

    width = max((len(name) for name, _, _, _ in changes), default=0)
    for name, current, policy, reason in changes:
        print(f"  {name:{width}}  {current} -> {policy:7}  ({reason})", file=sys.stderr)

    if not args.apply:
        print(
            f"\n{len(changes)} policies and {count_updates} filing counts would change. "
            "Re-run with --apply to write them.",
            file=sys.stderr,
        )
        return 0

    catalog_path.write_text(
        yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )
    print(f"\nupdated {len(changes)} policies and {count_updates} filing counts in {catalog_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
