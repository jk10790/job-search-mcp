"""Must-haves listed, answered and reported by code (validation/requirements.py).

The end-to-end tests drive the real MCP functions (fit_prepare/fit_record,
tailor_start/tailor_record/tailor_draft) with scripted session answers, over a
flattened one-line posting like the Capital One one that motivated this.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import date

import pytest

from job_search_mcp.services.discover_roles_service import DiscoverRolesService
from job_search_mcp.storage import resume_store, user_store
from job_search_mcp.storage.cache_store import get_cache_store
from job_search_mcp.validation import requirements as rq
from tests.test_session_flow import (
    FIT_EVALUATE_JSON,
    JD_ANALYZE_JSON,
    RESUME_PARSE_JSON,
    FakeATSProvider,
    _text_for,
)
from job_search_mcp.tools import triage as triage_tools
from job_search_mcp.tools import tailor as tailor_tools
from job_search_mcp.tools import common
from job_search_mcp.pipelines import resumable

POSTING = (
    "Principal Architect, Capital One. We build cloud-first banking products and need an architect who "
    "can guide several teams from idea to production, working closely with product and design partners "
    "across the business every single day. Basic Qualifications: Bachelor's Degree or higher in Computer "
    "Science or a related quantitative field (or equivalent practical experience) At least 7 years of "
    "experience in all of the following: Software engineering and solution architecture Enterprise "
    "architecture and design patterns Cloud computing (AWS, Microsoft Azure, Google Cloud) Data "
    "architecture Preferred Qualifications: Master's degree in Computer Science At least 3 years of "
    "experience in financial services Capital One is an equal opportunity employer."
)
Q_DEGREE = "Bachelor's Degree or higher in Computer Science or a related quantitative field (or equivalent practical experience)"
Q_SWE = "Software engineering and solution architecture"
Q_ENT = "Enterprise architecture and design patterns"
Q_CLOUD = "Cloud computing (AWS, Microsoft Azure, Google Cloud)"
Q_DATA = "Data architecture"


def _mh(quote, terms, years, kind):
    return {"quote": quote, "terms": terms, "years": years, "kind": kind}


GOOD_LIST = [
    _mh(Q_DEGREE, ["Computer Science"], None, "education"),
    _mh(Q_SWE, ["software engineering", "solution architecture"], 7, "experience"),
    _mh(Q_ENT, ["enterprise architecture", "design patterns"], 7, "experience"),
    _mh(Q_CLOUD, ["Cloud computing", "AWS"], 7, "experience"),
    _mh(Q_DATA, ["Data architecture"], 7, "experience"),
]

RESUME = """Jane Doe
Senior Software Engineer

Summary
Software engineer with over 13 years of experience.

Experience
Principal Engineer, Globex
January 2022 - June 2025
- Led solution architecture and design patterns for the payments platform
Senior Engineer, Initech
April 2019 - January 2022
- Built Cloud computing workloads on AWS and migrated data
Engineer, Hooli
Mar 2012 - Mar 2019
- Software engineering of backend services

Education
B.S. Computer Science, State University, 2011

Skills
Python, AWS, Kafka
"""
E_DEGREE = "B.S. Computer Science, State University, 2011"
E_SWE = "Software engineering of backend services"
E_ENT = "Led solution architecture and design patterns for the payments platform"
E_CLOUD = "Built Cloud computing workloads on AWS and migrated data"


def _chk(i, status, *quotes):
    return {"id": f"M{i}", "status": status, "resume_quotes": list(quotes)}


GOOD_CHECKS = [
    _chk(1, "shown", E_DEGREE),
    _chk(2, "shown", E_SWE),
    _chk(3, "shown", E_ENT),
    _chk(4, "shown", E_CLOUD),
    _chk(5, "not_shown"),
]

DRAFT = """# Jane Doe
Senior Software Engineer

# Professional Experience
**Principal Engineer**, Globex (January 2022 - June 2025)
- Led solution architecture and design patterns for the payments platform
**Senior Engineer**, Initech (April 2019 - January 2022)
- Built Cloud computing workloads on AWS and migrated data
**Engineer**, Hooli (March 2012 - March 2019)
- Software engineering of backend services

# Education
B.S. Computer Science, State University, 2011

# Skills
Python, AWS, Kafka, Terraform
"""


# ------------------------------------------------------------------ fixtures / drivers


@pytest.fixture(autouse=True)
def _fresh():
    get_cache_store().clear_all()
    resume_store.save_resume(RESUME, "test fixture")
    yield


@pytest.fixture
def me(monkeypatch):
    uid = {"id": user_store.LOCAL_USER_ID}["id"]
    monkeypatch.setattr(common, "_service",
        lambda: DiscoverRolesService(provider=FakeATSProvider([])),
    )
    return uid


def _role(uid, raw_text=POSTING, n=[0]):
    n[0] += 1
    return user_store.save_or_merge_discovered_role_for_user(
        uid,
        {
            "canonical_url": f"https://boards.example.com/req/{n[0]}",
            "source_urls": [f"https://boards.example.com/req/{n[0]}"],
            "source_domain": "boards.example.com",
            "company": "Capital One",
            "job_title": "Principal Architect",
            "raw_text": raw_text,
        },
    )["id"]


def _jd(must_haves):
    data = copy.deepcopy(JD_ANALYZE_JSON)
    data["must_haves"] = must_haves
    return json.dumps(data)


def _fit(checks, score=6, should_apply=True):
    data = dict(FIT_EVALUATE_JSON, fit_score=score, should_apply=should_apply, requirement_checks=checks)
    return json.dumps(data)


def _handle(resp):
    return (
        re.search(r"task: (\S+)", resp).group(1),
        re.search(r"run_id: (\S+)", resp).group(1),
        re.search(r"prepare_token: (\S+)", resp).group(1),
    )


def _drive(resp, record, until, answers):
    """Answer canned questions until the question for task `until` is shown; returns that response."""
    for _ in range(12):
        task, run_id, token = _handle(resp)
        if task == until:
            return resp
        resp = record(run_id, token, answers.get(task) or _text_for(task))
    raise AssertionError(resp[:300])


def _fit_driver(role_id):
    return triage_tools.fit_prepare(role_id), lambda run, tok, text: triage_tools.fit_record(role_id, run, tok, text)


def _tailor_driver(role_id):
    return tailor_tools.tailor_start(role_id), tailor_tools.tailor_record


def _answers(**kw):
    base = {"resume.parse": json.dumps(RESUME_PARSE_JSON), "jd.analyze": _jd(GOOD_LIST)}
    base.update(kw)
    return base


# ------------------------------------------------------------------ A: the list


def test_omitted_cloud_must_have_is_rejected_by_name_and_the_same_token_retries(me):
    first, record = _fit_driver(_role(me))
    resp = _drive(first, record, "jd.analyze", _answers())
    _, run_id, token = _handle(resp)
    short = [m for m in GOOD_LIST if m["quote"] != Q_CLOUD]

    rejected = record(run_id, token, _jd(short))
    assert rejected.startswith("Not recorded")
    assert "Cloud computing" in rejected and "same token" in rejected
    assert rejected.count("\n") <= 1  # one or two lines

    again = record(run_id, token, _jd(GOOD_LIST))  # same token, complete list
    assert "task: fit.evaluate" in again and "M5" in again and Q_CLOUD in again


def test_coverage_is_accepted_after_two_rejections_and_reported_as_not_checked(me):
    first, record = _fit_driver(_role(me))
    resp = _drive(first, record, "jd.analyze", _answers())
    _, run_id, token = _handle(resp)
    short = _jd([m for m in GOOD_LIST if m["quote"] != Q_CLOUD])

    assert record(run_id, token, short).startswith("Not recorded")
    assert record(run_id, token, short).startswith("Not recorded")
    third = record(run_id, token, short)  # accepted: coverage can no longer reject
    assert "task: fit.evaluate" in third
    four = [_chk(1, "shown", E_DEGREE), _chk(2, "shown", E_SWE), _chk(3, "shown", E_ENT), _chk(4, "not_shown")]
    final = _finish_fit(third, record, four)
    assert "NOT CHECKED" in final and "Cloud computing" in final


def _finish_fit(resp, record, checks, score=6):
    _, run_id, token = _handle(resp)
    return record(run_id, token, _fit(checks, score=score))


def test_a_list_with_a_quote_not_in_the_posting_is_rejected_without_using_a_coverage_try(me):
    first, record = _fit_driver(_role(me))
    resp = _drive(first, record, "jd.analyze", _answers())
    _, run_id, token = _handle(resp)
    bad = GOOD_LIST + [_mh("Ten years of Rust", ["Rust"], 10, "experience")]
    for _ in range(3):  # never "accepted after tries": a wrong quote is not a coverage problem
        out = record(run_id, token, _jd(bad))
        assert out.startswith("Not recorded") and "Ten years of Rust" in out


def test_check_must_haves_validates_terms_years_and_kind():
    bad = [
        _mh(Q_DATA, ["Data architecture", "nonexistent thing"], 7, "experience"),
        _mh(Q_ENT, ["enterprise architecture"], 9, "experience"),
        _mh(Q_SWE, ["a b c d e"], None, "experience"),
        _mh(Q_CLOUD, ["AWS"], 7, "wizardry"),
    ]
    result = rq.check_must_haves(POSTING, bad)
    text = " | ".join(result.problems)
    assert "nonexistent thing" in text and "years 9" in text and "more than 4 words" in text and "kind" in text
    assert result.items == []


def test_numbers_and_whitespace_case_are_matched_loosely():
    flat = rq.check_must_haves(POSTING, [_mh(Q_DATA.upper().replace("DATA", "data  "), ["DATA ARCHITECTURE"], 7, "experience")])
    assert not flat.problems and flat.items[0]["id"] == "M1" and flat.items[0]["quote"] == "Data architecture"


def test_flattened_posting_coverage_names_what_is_left_out():
    result = rq.check_must_haves(POSTING, GOOD_LIST[:2])
    assert result.section_found
    joined = " ".join(result.uncovered)
    assert "Enterprise architecture" in joined
    assert "Master" not in joined and "equal opportunity" not in joined  # preferred / EEO are outside the section
    assert rq.check_must_haves(POSTING, GOOD_LIST).uncovered == []


MULTILINE = """Backend Engineer

About the role
We build things.

What you'll need:
- 5+ years of experience with Python
- Experience with PostgreSQL and Redis
- Bachelor's degree in Computer Science

Nice to have:
- Rust

Benefits
- Free lunch
"""


def test_multiline_bulleted_posting_coverage():
    items = [_mh("5+ years of experience with Python", ["Python"], 5, "experience"),
             _mh("Experience with PostgreSQL and Redis", ["PostgreSQL", "Redis"], None, "skill")]
    result = rq.check_must_haves(MULTILINE, items)
    assert result.section_found and len(result.uncovered) == 1 and "Bachelor" in result.uncovered[0]
    items.append(_mh("Bachelor's degree in Computer Science", ["Computer Science"], None, "education"))
    assert rq.check_must_haves(MULTILINE, items).uncovered == []


LABELLED = """Frontend Engineer

What you'll need:
Frontend Expertise: Proficient in React and TypeScript
Testing: Experience with Jest and Cypress

Benefits
- Free lunch
"""


def test_a_quote_that_leaves_out_the_label_before_it_still_covers_the_requirement():
    items = [_mh("Proficient in React and TypeScript", ["React", "TypeScript"], None, "skill"),
             _mh("Experience with Jest and Cypress", ["Jest", "Cypress"], None, "skill")]
    result = rq.check_must_haves(LABELLED, items)
    assert not result.problems and result.uncovered == []
    assert rq.check_must_haves(LABELLED, items[:1]).uncovered == ["Testing: Experience with Jest and Cypress"]


def test_posting_without_headings_is_not_rejected_and_says_so():
    text = "We need a Python engineer who knows Kafka. You will build pipelines all day long."
    result = rq.check_must_haves(text, [_mh("Python engineer who knows Kafka", ["Python", "Kafka"], None, "skill")])
    assert not result.problems and not result.section_found and result.uncovered == []
    report = rq.build_report(result.items, [_chk(1, "shown", "x")], "x", model_score=6, model_should_apply=True,
                             audit={"section_found": False})
    assert "required section not found; list is the model's reading" in rq.render_block(report)


# ------------------------------------------------------------------ B: answering the list


def _to_fit_question(me):
    first, record = _fit_driver(_role(me))
    resp = _drive(first, record, "fit.evaluate", _answers())
    return record, *_handle(resp)[1:]


def test_tailoring_a_role_just_evaluated_does_not_ask_fit_evaluate_again(me):
    role_id = _role(me)
    first, record = _fit_driver(role_id)
    resp = _drive(first, record, "fit.evaluate", _answers())
    _, run_id, token = _handle(resp)
    assert record(run_id, token, _fit(GOOD_CHECKS)).startswith("fit recorded")

    resp = tailor_tools.tailor_start(role_id)
    asked = []
    for _ in range(12):
        if resp.startswith("tailor run"):
            break
        task, run_id, token = _handle(resp)
        asked.append(task)
        resp = tailor_tools.tailor_record(run_id, token, _answers(**{"tailor.medium": DRAFT, "resume.humanize": DRAFT}).get(task) or _text_for(task))

    assert "fit.evaluate" not in asked and asked, asked


def test_missing_extra_duplicate_and_invented_answers_are_rejected_and_retry_works(me):
    record, run_id, token = _to_fit_question(me)

    out = record(run_id, token, _fit(GOOD_CHECKS[:4]))
    assert out.startswith("Not recorded") and "missing M5" in out and "Data architecture" in out
    assert "unknown id" in record(run_id, token, _fit(GOOD_CHECKS + [_chk(9, "not_shown")]))
    assert "answered twice" in record(run_id, token, _fit(GOOD_CHECKS + [_chk(1, "shown", E_DEGREE)]))
    assert "no resume_quotes" in record(run_id, token, _fit([_chk(1, "shown")] + GOOD_CHECKS[1:]))
    invented = [_chk(1, "shown", "Led a team of 40 engineers at Google")] + GOOD_CHECKS[1:]
    out = record(run_id, token, _fit(invented))
    assert "not word for word in the resume" in out and "Led a team of 40" in out

    ok = record(run_id, token, _fit(GOOD_CHECKS))  # the token survived every rejection
    assert ok.startswith("fit recorded")


def test_score_is_capped_when_a_hard_requirement_is_not_shown_and_the_block_says_why(me):
    record, run_id, token = _to_fit_question(me)
    out = record(run_id, token, _fit(GOOD_CHECKS, score=6, should_apply=True))
    assert out.startswith("fit recorded for") and ": 4/10, should_apply=False" in out
    assert "model said 6; capped at 4" in out and "M5 not shown (7 years required)" in out
    assert out.count("Show this block to the user unchanged") == 1
    assert "Requirement check (5 must-haves, all 5 checked)" in out


def test_years_are_counted_from_the_dates_of_the_job_the_quote_sits_under(me):
    record, run_id, token = _to_fit_question(me)
    out = record(run_id, token, _fit(GOOD_CHECKS))
    assert "2.8 of 7 years shown" in out  # AWS line under April 2019 - January 2022
    assert re.search(r"M4 \[partial\].*\(model said shown\)", out)
    assert re.search(r"M2 \[shown\]", out)  # Mar 2012 - Mar 2019 is exactly 7
    assert re.search(r"M3 \[partial\].*3\.5 of 7", out)


def test_years_unit_cases():
    today = date(2026, 6, 1)
    resume = "Experience\nDev, A Corp\n2019-2021\n- built x\nDev, B Corp (Mar 2016 - Dec 2018)\n- built x too\nLead, C\nJan 2024 - Present\n- led y\n\nSkills\nx, y\n"
    years, _ = rq.years_shown(resume, ["built x"], today)
    assert years == pytest.approx(58 / 12)  # Mar 2016-Dec 2018 (34 months) + 2019-2021 (24: a bare end year adds nothing)
    years, _ = rq.years_shown(resume, ["led y"], today)
    assert years == pytest.approx((2026 * 12 + 6 - (2024 * 12 + 1) + 1) / 12)  # Present = today
    years, note = rq.years_shown(resume, ["x, y"], today)  # Skills adds nothing
    assert years is None and "unknown" in note
    years, note = rq.years_shown("Summary\nOver 13 years of software engineering\n", ["Over 13 years of software engineering"], today)
    assert years is None and "unknown" in note
    years, note = rq.years_shown("Experience\nDev, A\n2019-2021\n- x\nSummary\nOver 13 years of software engineering\n",
                                 ["over 13 years of software engineering"], today)
    assert years is None and "13 years stated, not dated" in note
    # overlapping jobs are merged, not added twice
    overlap = "Experience\nA\n2018-2020\n- kk\nB\n2019-2021\n- kk\n"
    assert rq.years_shown(overlap, ["- kk"], today)[0] == pytest.approx(3.0)


def test_unknown_years_are_never_guessed_and_do_not_downgrade():
    report = rq.build_report(
        [{"id": "M1", "quote": "7 years of Go", "terms": ["Go"], "years": 7.0, "kind": "experience"}],
        [_chk(1, "shown", "Go services")], "Skills\nGo services\n", model_score=7, model_should_apply=True,
    )
    row = report["checks"][0]
    assert row["status"] == "shown" and row["years_shown"] is None and "years unknown" in row["years_note"]
    assert report["score"] == 7 and not report["cap_reason"]
    assert "years unknown" in rq.render_block(report)


# ------------------------------------------------------------------ C/D: tailor_draft block


def _tailor_to_draft(me, checks=GOOD_CHECKS, draft=DRAFT):
    first, record = _tailor_driver(_role(me))
    answers = _answers(**{"fit.evaluate": _fit(checks), "resume.humanize": draft, "tailor.medium": draft})
    resp = first
    for _ in range(12):
        if "finished" in resp and resp.startswith("tailor run"):
            break
        task, run_id, token = _handle(resp)
        resp = record(run_id, token, answers.get(task) or _text_for(task))
    run_id = re.search(r"tailor run (\S+) finished", resp).group(1)
    return run_id, tailor_tools.tailor_draft(run_id)


def test_tailor_draft_shows_the_block_recruiter_search_and_new_skills_with_no_ats_score(me):
    run_id, out = _tailor_to_draft(me)
    assert rq.BLOCK_PREFIX in out and "Requirement check (5 must-haves, all 5 checked)" in out
    assert "ATS" not in out.split("--- draft")[0]
    assert "Recruiter search" in out and "Data architecture (M5): nowhere -- add only if true" in out
    assert "AWS (M4): Skills" in out
    assert "NEW, not in your resume" in out and "Terraform" in out
    # the verdicts did not move because the draft was written
    assert "2.8 of 7 years shown" in out
    assert out.index("Requirement check") < out.index("--- draft")
    assert "ats_score_object" not in out


def test_runs_finished_before_this_change_say_so(me, monkeypatch):
    run_id, _ = _tailor_to_draft(me)
    row = resumable.get_run(run_id)
    fields = row["context"]["fields"]
    fields["evaluation"].pop("requirement_report", None)
    user_store.update_pipeline_run(run_id, context=row["context"])
    assert rq.NO_RECORD_LINE in tailor_tools.tailor_draft(run_id)


def test_block_is_on_page_one_only_and_complete_under_a_small_cap(me, monkeypatch):
    long = DRAFT + "\n".join(f"- extra line {i} about Python services" for i in range(300))
    run_id, _ = _tailor_to_draft(me, draft=long)
    monkeypatch.setattr(tailor_tools, "TOKEN_CAP", 1800)
    page1 = tailor_tools.tailor_draft(run_id)
    assert page1.count("Requirement check (5 must-haves") == 1 and "more line(s)" in page1
    assert "Requirement check" not in tailor_tools.tailor_draft(run_id, offset=5)


# ------------------------------------------------------------------ C: recruiter search, pure


def test_search_is_word_for_word_with_symbols_hyphens_and_no_plural_match():
    draft = ("# Experience\nBackend Engineer, Acme (2020 - 2022)\n- Wrote C++ and C# services on .NET with CI/CD pipelines\n"
             "- Built event-driven systems and microservices\n# Skills\nC++, Kubernetes\n")
    mh = [{"id": "M1", "quote": "q", "kind": "skill", "years": None,
           "terms": ["C++", "C#", ".NET", "CI/CD", "event-driven", "microservice", "C", "Kubernetes", "backend engineer"]}]
    where = {s["term"]: s["where"] for s in rq.recruiter_search(draft, mh, "Staff Backend Engineer")}
    assert where["C++"] == "Skills"  # C++ in the Skills section (also elsewhere): Skills wins over elsewhere
    assert where["C#"] == where[".NET"] == where["CI/CD"] == where["event-driven"] == "elsewhere in the resume only"
    assert where["microservice"] == "nowhere"  # plural "microservices" is not a word-for-word match
    assert where["C"] == "nowhere"  # not the C of C++ or C#
    assert where["Kubernetes"] == "Skills" and where["backend engineer"] == "job title"
    assert where["Staff Backend Engineer"] == "nowhere"
    assert rq.word_for_word("Java, JavaScript", "Java") and not rq.word_for_word("JavaScript", "Java")


# ------------------------------------------------------------------ E: strictness only on the session path


def test_analyzed_jd_cache_is_versioned():
    from job_search_mcp.utils.agent_cache import get_agent_cache

    cache, store = get_agent_cache(), get_cache_store()
    store.put(cache.ANALYZED_JD_NAMESPACE, cache._hash_jd("some posting"), {"data": {"requirements": {}}})  # an old entry
    assert cache.get_analyzed_jd("some posting") is None
    cache.set_analyzed_jd("some posting", {"must_haves": []})
    assert cache.get_analyzed_jd("some posting")


# ------------------------------------------------------------------ review round: loopholes


def test_years_null_everywhere_is_rejected_by_name_without_a_coverage_escape(me):
    no_years = [dict(m, years=None) for m in GOOD_LIST]
    result = rq.check_must_haves(POSTING, no_years)
    assert any("no must-have has years 7" in p for p in result.problems)
    first, record = _fit_driver(_role(me))
    _, run_id, token = _handle(_drive(first, record, "jd.analyze", _answers()))
    for _ in range(4):  # never accepted: this is mechanical, not a coverage try
        assert "years 7" in record(run_id, token, _jd(no_years))
    assert "task: fit.evaluate" in record(run_id, token, _jd(GOOD_LIST))


def test_all_of_the_following_needs_the_years_on_every_item_after_it():
    partial = [dict(m) for m in GOOD_LIST]
    partial[4]["years"] = None
    partial[2]["years"] = None
    problems = rq.check_must_haves(POSTING, partial).problems
    assert len(problems) == 1 and "Data architecture" in problems[0] and "Enterprise architecture" in problems[0]
    assert "Bachelor" not in problems[0]  # before the lead-in: not governed by it
    assert rq.check_must_haves(POSTING, GOOD_LIST).problems == []


def test_optional_years_inside_the_section_do_not_trip_the_rule():
    text = "Requirements: Python engineer. 10+ years preferred. Knowledge of Kafka and Go."
    items = [_mh("Python engineer", ["Python"], None, "skill"), _mh("Knowledge of Kafka and Go", ["Kafka"], None, "skill")]
    assert rq.check_must_haves(text, items).problems == []


def test_a_lumped_quote_is_rejected():
    text = "Requirements: - Build services in Python. - Run Kafka clusters."
    one = _mh("Build services in Python. - Run Kafka clusters", ["Python"], None, "skill")
    assert any("lumps" in p for p in rq.check_must_haves(text, [one]).problems)
    sent = rq.check_must_haves("Requirements: Python skills. Strong Kafka knowledge.", [_mh("Python skills. Strong Kafka knowledge", ["Kafka"], None, "skill")])
    assert any("lumps" in p for p in sent.problems)
    each = rq.check_must_haves("Requirements: each of the following: Python Go", [_mh("each of the following: Python Go", ["Go"], None, "skill")])
    assert any("lumps" in p for p in each.problems)


def test_block_shows_full_quotes_and_up_to_three_resume_quotes():
    long_q = "Experience designing " + "large distributed systems " * 6 + "end to end"
    evidence = [f"evidence line number {i} " + "x" * 80 for i in range(5)]
    report = rq.build_report(
        [{"id": "M1", "quote": long_q, "terms": ["x"], "years": None, "kind": "skill"}],
        [_chk(1, "shown", *evidence)], "\n".join(evidence), model_score=7, model_should_apply=True)
    block = rq.render_block(report)
    assert long_q in block and block.count("evidence line number") == 3 and "+2 more" in block


def test_search_tries_the_short_title_and_words_the_elsewhere_note_correctly():
    draft = "# Experience\nStaff Software Engineer, Acme (2020 - 2022)\n- Built Kafka pipelines\n# Skills\nPython\n"
    mh = [{"id": "M1", "quote": "q", "kind": "skill", "years": None, "terms": ["Kafka", "Go"]}]
    search = rq.recruiter_search(draft, mh, "Staff Software Engineer - Cloud Platform")
    assert search[0]["where"] == "job title"
    block = rq.render_block({"checks": [], "section_found": True}, search, None)
    assert "Kafka (M1): elsewhere in the resume only -- not in titles or Skills" in block
    assert "Go (M1): nowhere -- add only if true" in block


def test_new_in_draft_flags_technologies_slipped_into_bullets_and_summary():
    original = "Experience\nDev, Acme\n2019-2021\n- built backend services in Python\nSkills\nPython\n"
    draft = ("Summary\nEngineer who ships Terraform modules.\nExperience\nDev, Acme\n2019-2021\n"
             "- built backend services in Python with Kubernetes and gRPC, on node.js and C++\n- led the team\nSkills\nPython\n")
    names = rq.new_in_draft(original, draft)["names or terms"]
    assert {"Terraform", "Kubernetes", "gRPC", "node.js", "C++"} <= set(names)
    assert "Engineer" not in names and "Python" not in names and "led" not in names


# ------------------------------------------------------------------ guardrail hardening

TODAY = date(2026, 6, 1)


def _one(years=7.0, quote="7 years of Go"):
    return [{"id": "M1", "quote": quote, "terms": ["Go"], "years": years, "kind": "experience"}]


def test_trivial_resume_quotes_are_rejected_but_single_letter_skills_pass():
    mh = [{"id": "M1", "quote": "Experience with C", "terms": ["C"], "years": None, "kind": "skill"}]
    resume = "Experience\nDev, A\n2019-2021\n- Wrote C and R code, plus C++ and C# tools\n"
    for bad in ("e", "the", "years", "xperience"):
        _, problems = rq.check_answers(mh, [_chk(1, "shown", bad)], resume)
        assert problems, bad
    for good in ("C", "R", "C++", "C#"):
        _, problems = rq.check_answers(mh, [_chk(1, "shown", good)], resume)
        assert not problems, good
    _, problems = rq.check_answers(mh, [_chk(1, "shown", "Python")], "Skills\nPythonic things\n")
    assert problems  # not on a word boundary
    assert rq.years_shown(resume, ["e"], TODAY)[0] is None  # years_shown shares the boundary rule
    assert rq.years_shown(resume, ["Wrote C"], TODAY)[0] is not None


def test_must_have_quotes_match_on_word_boundaries():
    check = rq.check_must_haves("Requirements: Experience with Pythonic code", [_mh("Python", ["Python"], None, "skill")])
    assert check.problems and not check.items


def test_years_dodge_quote_from_skills_is_downgraded_and_capped():
    resume = "Summary\nGo expert\nExperience\nDev, A\n2019-2021\n- built x\nSkills\nGo, Rust\n"
    report = rq.build_report(_one(), [_chk(1, "shown", "Go, Rust")], resume, model_score=8, model_should_apply=True, today=TODAY)
    row = report["checks"][0]
    assert row["status"] == "partial" and row["model_status"] == "shown"
    assert report["score"] == 4 and not report["should_apply"]
    assert "M1: 7 years not confirmed by any dated job" in report["cap_reason"]
    partial = rq.build_report(_one(), [_chk(1, "partial", "Go, Rust")], resume, model_score=8, model_should_apply=True, today=TODAY)
    assert partial["score"] == 4


def test_years_dodge_exception_for_a_line_that_states_enough_years():
    resume = "Summary\n8 years of Go services\nExperience\nDev, A\n2019-2021\n- built x\n"
    ok = rq.build_report(_one(), [_chk(1, "shown", "8 years of Go services")], resume, model_score=8, model_should_apply=True, today=TODAY)
    assert ok["checks"][0]["status"] == "shown" and ok["score"] == 8
    assert "8 years stated, not dated" in ok["checks"][0]["years_note"]
    short = rq.build_report(_one(), [_chk(1, "shown", "3 years of Go services")], resume.replace("8 years", "3 years"),
                            model_score=8, model_should_apply=True, today=TODAY)
    assert short["checks"][0]["status"] == "partial" and short["score"] == 4


def test_month_ranges_are_inclusive_and_adjacent_jobs_add_up():
    one = "Experience\nA\nJan 2018 - Dec 2024\n- kk\n"
    assert rq.years_shown(one, ["- kk"], TODAY)[0] == pytest.approx(7.0)
    adjacent = "Experience\nA\nJan 2018-Dec 2020\n- kk\nB\nJan 2021-Dec 2023\n- kk\n"
    assert rq.years_shown(adjacent, ["- kk"], TODAY)[0] == pytest.approx(6.0)
    present = "Experience\nA\nJan 2026 - Present\n- kk\n"
    assert rq.years_shown(present, ["- kk"], TODAY)[0] == pytest.approx(6 / 12)


def test_empty_must_haves_are_a_coverage_rejection_and_say_nothing_was_checked():
    check = rq.check_must_haves("Requirements: Python and Go skills needed", [])
    assert check.empty and not check.problems
    assert "empty" in rq.rejection_message(check, coverage=True)
    assert rq.check_must_haves("", []).empty is False
    report = rq.build_report([], [], "x", model_score=7, model_should_apply=True)
    assert "Requirement check: NOTHING WAS CHECKED (no must-haves listed)" in rq.render_block(report)


def test_block_header_is_not_complete_when_text_is_unchecked_and_lists_the_rest():
    report = rq.build_report(_one(None, "Go"), [_chk(1, "not_shown")], "x", model_score=7, model_should_apply=True,
                             audit={"section_found": True, "uncovered": [f"thing {i}" for i in range(7)]})
    block = rq.render_block(report)
    assert "Requirement check (1 must-haves checked; some required text was NOT checked, see below)" in block
    assert "all 1 checked" not in block and "+3 more" in block


def test_a_flat_posting_lists_each_uncovered_sentence_separately():
    posting = ("Requirements: " + " ".join(f"You will build system{i} with kafka{i} tooling." for i in range(6)))
    check = rq.check_must_haves(posting, [_mh("You will build system0 with kafka0 tooling.", ["kafka0"], None, "skill")])
    assert len(check.uncovered) == 5 and all(len(u) < 60 for u in check.uncovered)


def test_adversarial_inputs_do_not_crash_and_stay_fast():
    import time
    nasty = ["", None, "(", "[a-z]+*", "C++", "ü", "​", "((((", "\\"]
    for q in nasty:
        rq.check_must_haves("Requirements: Python (3.x) [a-z]+* C++ ü", [{"quote": q, "terms": [q], "years": None, "kind": "skill"}, None, 3, []])
        rq.check_answers(_one(), [None, 5, {"id": "M1", "status": "shown", "resume_quotes": [q, None, 4]}], "Skills\nC++ (")
        rq.years_shown("Experience\nA\n2019-2021\n- (\n", [q], TODAY)
    rq.check_must_haves(None, None)
    big = "Requirements: " + "Know Python well and ship code. " * 1600
    start = time.perf_counter()
    check = rq.check_must_haves(big, [_mh("Know Python well and ship code.", ["Python"], None, "skill")])
    rq.years_shown("Experience\nA\n2019-2021\n" + "- kk\n" * 20000, ["- kk"], TODAY)
    assert time.perf_counter() - start < 1.0 and check.items


def test_an_empty_must_have_list_is_sent_back_twice_then_accepted_as_nothing_checked(me):
    first, record = _fit_driver(_role(me))
    resp = _drive(first, record, "jd.analyze", _answers())
    _, run_id, token = _handle(resp)
    assert record(run_id, token, _jd([])).startswith("Not recorded")
    assert record(run_id, token, _jd([])).startswith("Not recorded")
    third = record(run_id, token, _jd([]))
    assert "task: fit.evaluate" in third
    final = _finish_fit(third, record, [])
    assert "NOTHING WAS CHECKED" in final


CURLY = "Backend Engineer\n\nWhat you’ll need:\n- Bachelor’s degree in Computer Science\n- Experience with Redis\n\nBenefits\n- Free lunch\n"


def test_check_matches_on_straight_apostrophes_but_shows_the_posting_as_written():
    straight_quote = _mh("Bachelor's degree in Computer Science", ["Computer Science"], None, "education")
    result = rq.check_must_haves(CURLY, [straight_quote])
    assert not result.problems
    assert result.items[0]["quote"] == "Bachelor’s degree in Computer Science"
    assert result.uncovered == ["Experience with Redis"]
    uncovered_curly = rq.check_must_haves(CURLY.replace("Experience with Redis", "Don’t need Redis"), [straight_quote])
    assert uncovered_curly.uncovered == ["Don’t need Redis"]
