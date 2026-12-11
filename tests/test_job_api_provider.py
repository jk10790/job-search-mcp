from __future__ import annotations

import socket

import pytest

from job_search_mcp.services.discovery import job_api_provider
from job_search_mcp.services.discovery.ats_provider import (
    fetch_greenhouse_jobs,
    normalize_stub,
)
from job_search_mcp.config import settings
from job_search_mcp.services.discovery.job_api_provider import (
    PostingFetchBlocked,
    ingest_posting,
    normalize_dice_job,
    normalize_indeed_job,
    parse_indeed_markdown,
)
from job_search_mcp.services.discovery.posting_filters import posting_states
from job_search_mcp.services.discovery.source_catalog import TrackedCompany

_STUB_KEYS = {
    "title",
    "url",
    "company",
    "location",
    "locations",
    "declared_remote_mode",
    "compensation",
    "source_domain",
    "source_quality",
    "posted_at",
    "employment_type",
    "apply_url",
    "description_html",
    "description_text",
    "provider",
    "sponsorship_policy",
    "req_id",
}

# A clearance requirement the brief's `clearance` posting exclusion recognises.
CLEARANCE_TEXT = "This role requires an active security clearance to be considered."


def _greenhouse_company() -> TrackedCompany:
    return TrackedCompany(
        name="Acme",
        enabled=True,
        provider="greenhouse",
        careers_url="https://job-boards.greenhouse.io/acme",
        api_url="https://boards-api.greenhouse.io/v1/boards/acme/jobs",
        tags=[],
        sponsorship_policy="unknown",
    )


def test_normalize_stub_reference_shape_sanity():
    # Anchor _STUB_KEYS against the real normalize_stub, so a future change to
    # its field set fails this test rather than silently diverging from it.
    stub = normalize_stub({"title": "x"}, _greenhouse_company(), "greenhouse")
    assert set(stub.keys()) == _STUB_KEYS


def test_ingest_posting_stub_matches_normalize_stub_shape(monkeypatch):
    html = """
    <html><head><title>Backend Engineer at Acme</title>
    <meta property="og:site_name" content="Acme"></head>
    <body><main><h1>Backend Engineer</h1><p>Build things.</p></main></body></html>
    """
    monkeypatch.setattr(job_api_provider, "fetch_posting_html", lambda url, timeout=20: html)

    stub = ingest_posting("https://careers.example.com/jobs/backend-engineer")

    assert set(stub.keys()) == _STUB_KEYS
    assert stub["company"] == "Acme"
    assert stub["provider"] == "ingest"
    # This page carries no JSON-LD at all, so there is nothing for
    # `posting_extractor._extract_identifier` to read -- genuinely None, not
    # a value this path forgot to set. In particular NOT derived from the
    # URL, which is right there in `stub["url"]` and deliberately unused for
    # this. See `test_ingest_posting_carries_the_json_ld_identifier_as_req_id`
    # below for the case where the page does carry one.
    assert stub["req_id"] is None


def test_ingest_posting_carries_the_json_ld_identifier_as_req_id(monkeypatch):
    """Closes the tier C gap: a session-ingested posting whose page emits
    schema.org JSON-LD with an `identifier` now yields a real `req_id`, the
    same as an ATS-swept posting does -- see
    `posting_extractor._extract_identifier` and `tests/test_posting_extractor.py`
    for the identifier-shape coverage this end-to-end case builds on."""
    html = """
    <html><head><title>Backend Engineer at Acme</title>
    <script type="application/ld+json">
    {"@context": "https://schema.org/", "@type": "JobPosting", "title": "Backend Engineer",
     "identifier": {"@type": "PropertyValue", "name": "req", "value": "REQ-4821"},
     "hiringOrganization": {"@type": "Organization", "name": "Acme"}, "datePosted": "2026-04-01"}
    </script>
    </head>
    <body><main><h1>Backend Engineer</h1><p>Build APIs and distributed services.</p></main></body></html>
    """
    monkeypatch.setattr(job_api_provider, "fetch_posting_html", lambda url, timeout=20: html)

    stub = ingest_posting("https://careers.example.com/jobs/backend-engineer")

    assert set(stub.keys()) == _STUB_KEYS
    assert stub["req_id"] == "REQ-4821"


# --- Tier B fixtures: captured from live MCP calls on 2026-09-08 ---------
#
# Verbatim job object from a real Dice `search_jobs` response (one element of
# its top-level `{"data": [...], "metadata": {...}}` envelope). Used as-is,
# rather than a hand-invented dict, because every previous version of
# `normalize_dice_job` was written against guessed key names and passed its
# tests while reading fields Dice does not emit.
DICE_LIVE_JOB = {
    "id": "fe068735d53ac8d791944be0066cb142",
    "guid": "0027f9a9-9889-4a58-95c4-8482151a81c0",
    "title": "Staff Engineer, Admin",
    "summary": (
        "Position:Staff Engineer, Admin Location: Remote Work Auth: Unable to sponsorDuration: Perm "
        "... Strong experience wi"
    ),
    "postedDate": "2026-09-02T17:59:41Z",
    "modifiedDate": "2026-09-02T18:16:19Z",
    "jobLocation": None,
    "detailsPageUrl": "https://www.dice.com/job-detail/0027f9a9-9889-4a58-95c4-8482151a81c0?utm_source=claude-user&utm_medium=mcp",
    "salary": "Depends on Experience",
    "clientBrandId": "91171446",
    "companyPageUrl": "https://www.dice.com/company/91171446",
    "companyName": "Teknohire, Inc.",
    "employmentType": "Contract",
    "employerType": "Recruiter",
    "easyApply": True,
    "workFromHomeAvailability": "FALSE",
    "workplaceTypes": ["Remote"],
    "isRemote": True,
    "willingToSponsor": False,
    "score": 8253.709,
}

# The Indeed MCP's actual `search_jobs` output: ONE markdown string for the
# whole result set, `**Label:** value` lines per job, blank line between jobs.
# Note what is absent -- there is no description/body/snippet label at all.
INDEED_LIVE_RESPONSE = """**Job Title:** Senior Backend Engineer
**Job Id:** JOBSEARCH_11
**Company:** Example Co
**Location:** Austin, TX
**Posted on:** 3 days ago
**Job Type:** Full-time
**Compensation:** $180,000 - $210,000 a year
**View Job URL:** https://to.indeed.com/aa6699fd2bdk

**Job Title:** Staff Platform Engineer
**Job Id:** JOBSEARCH_12
**Company:** Widget Co
**Location:** Remote
**Posted on:** 1 day ago
**Job Type:** Full-time
**Compensation:** Not specified
**View Job URL:** https://to.indeed.com/bb7711aa9ckk
"""


def test_normalize_dice_job_maps_the_live_payload_keys():
    """The live Dice keys, not the guessed ones: `detailsPageUrl` (not `url`),
    `workplaceTypes`/`isRemote` (not `workplaceType`), and a `jobLocation` that
    is genuinely null."""
    stub = normalize_dice_job(DICE_LIVE_JOB)

    assert set(stub.keys()) == _STUB_KEYS
    assert stub["provider"] == "dice"
    assert stub["title"] == "Staff Engineer, Admin"
    assert stub["company"] == "Teknohire, Inc."

    # The miss that cost the most: with `url` empty there is no apply link and
    # no canonical URL for dedupe to key on.
    assert stub["url"] == DICE_LIVE_JOB["detailsPageUrl"]
    assert stub["apply_url"] == DICE_LIVE_JOB["detailsPageUrl"]
    assert stub["source_domain"] == "www.dice.com"

    # `workplaceTypes: ["Remote"]` -- the old lookup was for a singular
    # `workplaceType`, so this came out blank on an explicitly remote job.
    assert stub["declared_remote_mode"] == "remote"

    # `jobLocation` is null in the live payload. No location is invented from
    # the workplace type -- empty is the honest answer.
    assert stub["location"] == ""
    assert stub["locations"] == []

    assert stub["req_id"] == "fe068735d53ac8d791944be0066cb142"
    assert stub["sponsorship_policy"] == "no"  # willingToSponsor: False
    assert stub["compensation"] == "Depends on Experience"
    assert stub["employment_type"] == "Contract"
    assert stub["posted_at"] == "2026-09-02T17:59:41Z"
    # Dice's `summary`, carried as the body -- but it is a truncated preview,
    # see test_dice_truncated_summary_is_measured_against_the_real_threshold.
    assert stub["description_text"] == DICE_LIVE_JOB["summary"]


def test_normalize_dice_job_falls_back_to_is_remote_and_refuses_to_guess_a_mixed_list():
    from_flag = normalize_dice_job({"title": "T", "companyName": "C", "isRemote": True})
    assert from_flag["declared_remote_mode"] == "remote"

    # Several declared workplace types is not a declaration of one mode.
    mixed = normalize_dice_job({"title": "T", "companyName": "C", "workplaceTypes": ["Remote", "Hybrid"]})
    assert mixed["declared_remote_mode"] == ""

    onsite = normalize_dice_job({"title": "T", "companyName": "C", "workplaceTypes": ["On-Site"], "isRemote": False})
    assert onsite["declared_remote_mode"] == "onsite"


def test_normalize_dice_job_never_derives_req_id_from_the_url():
    stub = normalize_dice_job(
        {
            "title": "Senior Platform Engineer",
            "companyName": "Example Co",
            "detailsPageUrl": "https://www.dice.com/job-detail/xyz",
        }
    )
    # No id/guid in this payload -- the "xyz" sitting in the URL must not leak in.
    assert stub["req_id"] is None


def test_parse_indeed_markdown_splits_the_real_markdown_response():
    jobs = parse_indeed_markdown(INDEED_LIVE_RESPONSE)

    assert len(jobs) == 2
    assert jobs[0]["job_title"] == "Senior Backend Engineer"
    assert jobs[0]["company"] == "Example Co"
    assert jobs[0]["view_job_url"] == "https://to.indeed.com/aa6699fd2bdk"
    assert jobs[1]["job_title"] == "Staff Platform Engineer"
    # No body label exists in the response, so no key for one appears here.
    assert not {"description", "summary", "snippet"} & set(jobs[0])


def test_normalize_indeed_job_has_no_body_and_never_uses_the_positional_job_id():
    job = parse_indeed_markdown(INDEED_LIVE_RESPONSE)[0]
    assert job["job_id"] == "JOBSEARCH_11"  # present in the input...

    stub = normalize_indeed_job(job)

    assert set(stub.keys()) == _STUB_KEYS
    assert stub["provider"] == "indeed"
    assert stub["title"] == "Senior Backend Engineer"
    assert stub["url"] == "https://to.indeed.com/aa6699fd2bdk"
    assert stub["employment_type"] == "Full-time"

    # ...and deliberately not carried: JOBSEARCH_nn is this response's result
    # index, so it points at a different posting in the next search. Feeding it
    # to role_sightings.req_id would manufacture reposts and body drift in
    # freshness.py -- the same reason _extract_req_id refuses URL-derived ids.
    assert stub["req_id"] is None

    # Indeed publishes no body of any kind in this response.
    assert stub["description_text"] is None
    assert stub["description_html"] is None


def test_a_bodyless_indeed_stub_states_no_exclusion_vacuously():
    """The reason `ingest_jobs` must refuse a bodyless stub rather than trust
    the exclusions: with no text to match they report nothing, which is
    indistinguishable from a genuinely clean posting."""
    stub = normalize_indeed_job(parse_indeed_markdown(INDEED_LIVE_RESPONSE)[0])

    assert not posting_states("clearance", stub["title"], stub["description_text"] or "")
    assert posting_states("clearance", stub["title"], CLEARANCE_TEXT)


def test_dice_truncated_summary_is_measured_against_the_real_threshold():
    """Dice's `summary` is a preview (~500 chars, cut mid-word), not the body.
    Whether it clears `discover_min_extracted_text_chars` decides whether
    `ingest_jobs` saves a Dice job at all, so pin the comparison rather than
    leaving it incidental."""
    stub = normalize_dice_job(DICE_LIVE_JOB)
    body = stub["description_text"]

    # The captured sample's summary was elided in transit, so it is short; a
    # real ~500-char Dice summary clears the 350-char threshold.
    assert len(body) < settings.discover_min_extracted_text_chars
    real_length_summary = normalize_dice_job({**DICE_LIVE_JOB, "summary": "x" * 500})
    assert len(real_length_summary["description_text"]) >= settings.discover_min_extracted_text_chars


def test_hydrate_stub_body_replaces_the_dice_preview_with_the_fetched_body(monkeypatch):
    """P4's mechanism at the unit level: the stub that reaches the guardrails
    must carry the fetched posting body, not Dice's ~500-char preview -- a
    clearance stated below that truncation is otherwise unmatchable."""
    page = (
        "<html><head><title>Staff Engineer, Admin at Teknohire, Inc.</title>"
        '<meta property="og:site_name" content="Teknohire, Inc."></head>'
        "<body><main><h1>Staff Engineer, Admin</h1><p>"
        + "Own the admin platform end to end. " * 20
        + CLEARANCE_TEXT
        + "</p></main></body></html>"
    )
    fetched: list[str] = []

    def _fetch(url, timeout=20):
        fetched.append(url)
        return page

    monkeypatch.setattr(job_api_provider, "fetch_posting_html", _fetch)

    preview_stub = normalize_dice_job(DICE_LIVE_JOB)
    hydrated, note = job_api_provider.hydrate_stub_body(preview_stub)

    assert fetched == [DICE_LIVE_JOB["detailsPageUrl"]]
    assert note is None, "a successful hydration has nothing to apologise for"
    assert "security clearance" in hydrated["description_text"].lower()
    assert hydrated["description_text"] != preview_stub["description_text"]
    # Everything else is the provider's structured data, left alone.
    assert {key: value for key, value in hydrated.items() if key != "description_text"} == {
        key: value for key, value in preview_stub.items() if key != "description_text"
    }
    # And the clearance exclusion that could match nothing in the preview now
    # has the text it needs.
    assert not posting_states("clearance", "", preview_stub["description_text"])
    assert posting_states("clearance", "", hydrated["description_text"])


def test_hydrate_stub_body_keeps_the_preview_and_says_why_when_the_fetch_fails(monkeypatch):
    def _raise(url, timeout=20):
        raise PostingFetchBlocked("robots.txt disallows fetching")

    monkeypatch.setattr(job_api_provider, "fetch_posting_html", _raise)

    preview_stub = normalize_dice_job(DICE_LIVE_JOB)
    hydrated, note = job_api_provider.hydrate_stub_body(preview_stub)

    assert hydrated == preview_stub
    assert note and "fetch refused" in note
    assert "robots.txt" in note


def test_hydrate_stub_body_keeps_the_preview_when_the_page_parses_to_less_text(monkeypatch):
    """A page that yields less text than the preview is a failed extraction,
    not a shorter posting -- taking it would hand the guardrails LESS to read
    than they already had."""
    monkeypatch.setattr(
        job_api_provider,
        "fetch_posting_html",
        lambda url, timeout=20: "<html><body><main><h1>Staff Engineer</h1><p>Apply now.</p></main></body></html>",
    )

    preview_stub = normalize_dice_job({**DICE_LIVE_JOB, "summary": "x " * 300})
    hydrated, note = job_api_provider.hydrate_stub_body(preview_stub)

    assert hydrated == preview_stub
    assert note and "no more than the provider's" in note


def test_hydrate_stub_body_refuses_an_out_of_scope_url_without_fetching(monkeypatch):
    def _must_not_fetch(url, timeout=20):
        raise AssertionError("an out-of-scope host must not be fetched at all")

    monkeypatch.setattr(job_api_provider, "fetch_posting_html", _must_not_fetch)

    stub = normalize_indeed_job(parse_indeed_markdown(INDEED_LIVE_RESPONSE)[0])
    hydrated, note = job_api_provider.hydrate_stub_body(stub)

    assert hydrated == stub
    assert note and "out of scope" in note


def test_fetch_posting_html_refuses_out_of_scope_domains():
    with pytest.raises(PostingFetchBlocked):
        job_api_provider.fetch_posting_html("https://www.linkedin.com/jobs/view/12345")


def test_fetch_posting_html_respects_robots_disallow(monkeypatch):
    class _DenyAllParser:
        def can_fetch(self, agent, url):
            return False

    monkeypatch.setattr(job_api_provider, "_robots_parser", lambda url: _DenyAllParser())

    with pytest.raises(PostingFetchBlocked):
        job_api_provider.fetch_posting_html("https://careers.example.com/jobs/1")


def test_ats_and_ingest_paths_both_carry_the_clearance_text(monkeypatch):
    """The criterion that matters most: a posting ingested via `ingest_posting`
    carries a body the same exclusions can read as one from the ATS sweep.
    """
    # --- Tier A: the ATS sweep path ---
    gh_payload = {
        "jobs": [
            {
                "title": "Senior Backend Engineer",
                "absolute_url": "https://job-boards.greenhouse.io/acme/jobs/1",
                "location": {"name": "Remote - United States"},
                "updated_at": "2026-01-01T00:00:00Z",
                "content": f"<p>{CLEARANCE_TEXT}</p>",
            }
        ]
    }
    ats_stub = fetch_greenhouse_jobs(gh_payload, _greenhouse_company())[0]

    # --- Tier C: the session-found-URL ingest path ---
    html = f"""
    <html><head><title>Senior Backend Engineer at Acme</title>
    <meta property="og:site_name" content="Acme"></head>
    <body><main>
    <h1>Senior Backend Engineer</h1>
    <p>{CLEARANCE_TEXT}</p>
    <p>Build distributed systems at scale.</p>
    </main></body></html>
    """
    monkeypatch.setattr(job_api_provider, "fetch_posting_html", lambda url, timeout=20: html)
    ingest_stub = ingest_posting("https://boards.example.com/careers/acme-backend")

    for stub, label in ((ats_stub, "ats sweep"), (ingest_stub, "session ingest")):
        assert "security clearance" in (stub.get("description_text") or "").lower(), label
        assert posting_states("clearance", stub["title"], stub["description_text"]), label


def _resolve_to(monkeypatch, mapping):
    def _getaddrinfo(host, port, *a, **k):
        if len(host) > 63 and "." not in host[:64]:
            raise UnicodeError("label too long")
        if host not in mapping:
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (mapping[host], port or 0))]

    monkeypatch.setattr(job_api_provider.socket, "getaddrinfo", _getaddrinfo)


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch):
    _resolve_to(monkeypatch, {"careers.example.com": "93.184.216.34", "www.linkedin.com": "93.184.216.34"})


class _Resp:
    def __init__(self, status=200, location=None, text="ok"):
        self.status_code, self.text = status, text
        self.headers = {"Location": location} if location else {}
        self.is_redirect = bool(location)

    def raise_for_status(self):
        pass


def _no_robots(monkeypatch):
    class _Allow:
        def can_fetch(self, agent, url):
            return True

    monkeypatch.setattr(job_api_provider, "_robots_parser", lambda url: _Allow())


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest",
        "http://localhost:22/",
        "http://127.0.0.1/",
        "http://10.0.0.5/x",
        "http://[::1]/",
        "file:///etc/passwd",
        "ftp://careers.example.com/x",
        "http://careers.example.com:99999/",
        "http://[bad/",
        "http://" + "a" * 70 + ".example.com/",
    ],
)
def test_fetch_posting_html_refuses_non_public_targets_without_connecting(monkeypatch, url):
    _resolve_to(monkeypatch, {"localhost": "127.0.0.1"})
    monkeypatch.setattr(
        job_api_provider.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("connected"))
    )
    with pytest.raises(PostingFetchBlocked):
        job_api_provider.fetch_posting_html(url)


def test_fetch_posting_html_refuses_a_host_that_resolves_privately(monkeypatch):
    _resolve_to(monkeypatch, {"evil.example.com": "192.168.1.9"})
    with pytest.raises(PostingFetchBlocked, match="not a public address"):
        job_api_provider.fetch_posting_html("https://evil.example.com/job")


def test_fetch_posting_html_checks_every_redirect_hop(monkeypatch):
    _no_robots(monkeypatch)
    calls = []

    def _get(url, **kw):
        calls.append((url, kw["allow_redirects"]))
        return _Resp(302, location="http://169.254.169.254/latest")

    monkeypatch.setattr(job_api_provider.requests, "get", _get)
    with pytest.raises(PostingFetchBlocked):
        job_api_provider.fetch_posting_html("https://careers.example.com/jobs/1")
    assert calls == [("https://careers.example.com/jobs/1", False)]


def test_fetch_posting_html_follows_a_public_redirect_and_caps_loops(monkeypatch):
    _no_robots(monkeypatch)
    hops = iter([_Resp(301, location="/jobs/2"), _Resp(200, text="<html>done</html>")])
    monkeypatch.setattr(job_api_provider.requests, "get", lambda url, **kw: next(hops))
    assert job_api_provider.fetch_posting_html("https://careers.example.com/jobs/1") == "<html>done</html>"

    monkeypatch.setattr(job_api_provider.requests, "get", lambda url, **kw: _Resp(302, location="/again"))
    with pytest.raises(PostingFetchBlocked, match="too many redirects"):
        job_api_provider.fetch_posting_html("https://careers.example.com/jobs/1")
