"""Nothing is dropped for who the candidate is or what they need unless their brief says so."""

from __future__ import annotations

import copy

import pytest

from job_search_mcp.services import brief_service as bs
from job_search_mcp.services.discovery import ats_provider
from job_search_mcp.services.discovery.posting_filters import POSTING_EXCLUSIONS, exclusion_names, posting_states
from tests.test_brief_service import COMPILE_PAYLOAD, _posting, _run_sweep, _sweep_payload

CITIZEN = "You must be a US citizen to be considered for this role."
NO_SPONSOR = "We are unable to sponsor work visas for this role."
CLEARANCE = "This position requires an active TS/SCI clearance."


def _compiled(*names, **overrides):
    payload = _sweep_payload(**overrides)
    payload["exclude_postings"] = list(names)
    return bs._compiled_brief_from_payload(payload)


@pytest.mark.parametrize(
    "name, text",
    [
        ("us_citizenship", CITIZEN),
        ("no_sponsorship", NO_SPONSOR),
        ("clearance", CLEARANCE),
        ("export_control", "Subject to ITAR export controls."),
    ],
)
def test_each_exclusion_matches_the_text_it_names_and_nothing_else(name, text):
    assert posting_states(name, "Backend Engineer", text)
    assert not posting_states(name, "Backend Engineer", "We build payment services in Python and love dogs.")


def test_discipline_exclusions_read_only_the_title_and_the_opening():
    opening = "We are hiring a frontend engineer to build our dashboards."
    buried = "Backend services. " * 60 + opening
    assert posting_states("frontend_role", "Engineer", opening)
    assert not posting_states("frontend_role", "Engineer", buried)


def test_every_exclusion_has_a_label_and_a_pattern():
    assert set(exclusion_names()) == set(POSTING_EXCLUSIONS)
    assert all(e.label and e.patterns for e in POSTING_EXCLUSIONS.values())


def test_with_no_brief_preference_a_frontend_engineer_and_a_citizen_only_role_are_kept():
    compiled = _compiled()
    for title, body in (("Frontend Engineer", CITIZEN), ("Staff Backend Engineer", f"{NO_SPONSOR} {CLEARANCE}")):
        verdict = bs.evaluate_hard_filters(compiled, _posting(title, raw_text=body))
        assert verdict.accepted, verdict


@pytest.mark.parametrize(
    "name, body, label",
    [
        ("us_citizenship", CITIZEN, "US citizenship"),
        ("no_sponsorship", NO_SPONSOR, "no visa sponsorship"),
        ("clearance", CLEARANCE, "a security clearance"),
    ],
)
def test_a_brief_that_asks_drops_the_posting_and_says_why(name, body, label):
    compiled = _compiled(name)
    verdict = bs.evaluate_hard_filters(compiled, _posting(raw_text=body))
    assert not verdict.accepted
    assert label in verdict.clause and label in verdict.reason
    assert bs.evaluate_hard_filters(compiled, _posting(raw_text="A plain posting.")).accepted


def test_a_brief_excluding_one_kind_keeps_the_others():
    compiled = _compiled("no_sponsorship")
    assert bs.evaluate_hard_filters(compiled, _posting(raw_text=CITIZEN)).accepted


def test_the_search_result_says_how_many_were_dropped_and_for_which_exclusion(monkeypatch):
    roles = [
        _posting("Staff Backend Engineer", raw_text=f"We build services. {NO_SPONSOR}"),
        _posting("Staff Platform Engineer", raw_text="We build services and welcome all candidates."),
    ]
    result, _ = _run_sweep(monkeypatch, {**_sweep_payload(), "exclude_postings": ["no_sponsorship"]}, roles)
    assert [r["job_title"] for r in result["roles"]] == ["Staff Platform Engineer"]
    warning = next(w for w in result["warnings"] if "Dropped" in w)
    assert warning.startswith("Dropped 1 by your brief") and "no visa sponsorship" in warning


def test_the_same_search_without_the_exclusion_drops_nothing(monkeypatch):
    roles = [_posting("Staff Backend Engineer", raw_text=f"We build services. {NO_SPONSOR} {CITIZEN}")]
    result, _ = _run_sweep(monkeypatch, _sweep_payload(), roles)
    assert len(result["roles"]) == 1
    assert not any("Dropped" in w for w in result["warnings"])


def test_an_unknown_exclusion_name_is_refused_when_compiling():
    payload = copy.deepcopy(COMPILE_PAYLOAD)
    payload["exclude_postings"] = ["nothing_like_this"]
    with pytest.raises(bs.BriefError, match="unknown name"):
        bs._compiled_brief_from_payload(payload)


def test_the_title_gate_admits_every_title_when_no_role_family_is_requested():
    stub = {"title": "Senior Frontend Engineer"}
    assert ats_provider.passes_title_gate(stub, {"role_families": [], "search_intent": ""})
