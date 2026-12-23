from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

pd = pytest.importorskip("pandas")
pytest.importorskip("openpyxl")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_sponsors  # noqa: E402


@pytest.mark.parametrize(
    "perm, lca, policy",
    [(2, 0, "yes"), (0, 3, "yes"), (0, 40, "yes"), (1, 2, "unknown"), (0, 0, "unknown")],
)
def test_classify_never_returns_no(perm, lca, policy):
    assert build_sponsors.classify(perm, lca)[0] == policy


def test_read_counts_keeps_only_certified_h1b(tmp_path):
    path = tmp_path / "lca.xlsx"
    pd.DataFrame(
        {
            "EMPLOYER_NAME": ["Acme"] * 4,
            "CASE_STATUS": ["Certified", "Certified", "Certified", "Denied"],
            "VISA_CLASS": ["H-1B", "E-3", "H-1B1 Singapore", "H-1B"],
        }
    ).to_excel(path, index=False)
    assert build_sponsors.read_counts([str(path)], "LCA")["acme"] == 1


def test_build_sponsors_apply_writes_counts(tmp_path, monkeypatch):
    perm, lca = tmp_path / "perm.xlsx", tmp_path / "lca.xlsx"
    pd.DataFrame({"EMPLOYER_NAME": ["Acme Inc"] * 2 + ["Held Inc"] * 2, "CASE_STATUS": ["Certified"] * 4}).to_excel(
        perm, index=False
    )
    pd.DataFrame(
        {
            "EMPLOYER_NAME": ["Acme Inc"] * 5 + ["Held Inc"] * 4,
            "CASE_STATUS": ["Certified"] * 9,
            "VISA_CLASS": ["H-1B"] * 9,
        }
    ).to_excel(lca, index=False)
    catalog = tmp_path / "catalog.yml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "sponsorship_period": "Oct 2025 - Sep 2026",
                "tracked_companies": [
                    {"name": "Acme", "sponsorship_policy": "unknown"},
                    # policy already 'yes' (hand-set), counts differ: must still be written
                    {"name": "Held", "sponsorship_policy": "yes", "h1b_filings": 1, "perm_filings": 0},
                    # nothing matched: existing values stay
                    {"name": "Nobody", "sponsorship_policy": "unknown", "h1b_filings": 7, "perm_filings": 3},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv",
        ["build_sponsors", "--perm", str(perm), "--lca", str(lca), "--catalog", str(catalog),
         "--sponsors-out", str(tmp_path / "sponsors.json"), "--apply"],
    )
    assert build_sponsors.main() == 0
    rows = {c["name"]: c for c in yaml.safe_load(catalog.read_text())["tracked_companies"]}
    assert (rows["Acme"]["h1b_filings"], rows["Acme"]["perm_filings"], rows["Acme"]["sponsorship_policy"]) == (5, 2, "yes")
    assert (rows["Held"]["h1b_filings"], rows["Held"]["perm_filings"]) == (4, 2)
    assert (rows["Nobody"]["h1b_filings"], rows["Nobody"]["perm_filings"]) == (7, 3)
