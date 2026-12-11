"""JSON-LD `JobPosting.identifier` extraction (tier C req_id closure).

`ExtractedPosting.identifier` feeds `job_api_provider.ingest_posting`'s stub
as `req_id`, so `role_sightings.req_id` -- and therefore `freshness.py`'s
`repost_count`/`body_drift` -- work for a session-ingested posting the same
way they work for an ATS-swept one. schema.org allows `identifier` to be
either a bare string or a `PropertyValue` object; each is tested explicitly,
along with the "JSON-LD present but no identifier" and "no JSON-LD at all"
cases, so a regression to either shape fails loudly rather than silently
returning None on half the boards that use it.
"""

from __future__ import annotations

from job_search_mcp.services.discovery.posting_extractor import (
    _extract_identifier,
    extract_posting_from_html,
)


def _html_with_json_ld(identifier_json: str) -> str:
    return f"""
    <html><head><title>Backend Engineer at Acme</title>
    <script type="application/ld+json">
    {{
      "@context": "https://schema.org/",
      "@type": "JobPosting",
      "title": "Backend Engineer",
      "identifier": {identifier_json},
      "hiringOrganization": {{"@type": "Organization", "name": "Acme"}},
      "datePosted": "2026-04-01"
    }}
    </script>
    </head>
    <body><main><h1>Backend Engineer</h1><p>Build APIs and distributed services.</p></main></body></html>
    """


_HTML_NO_IDENTIFIER = """
<html><head><title>Backend Engineer at Acme</title>
<script type="application/ld+json">
{"@context": "https://schema.org/", "@type": "JobPosting", "title": "Backend Engineer",
 "hiringOrganization": {"@type": "Organization", "name": "Acme"}, "datePosted": "2026-04-01"}
</script>
</head>
<body><main><h1>Backend Engineer</h1><p>Build APIs and distributed services.</p></main></body></html>
"""

_HTML_NO_JSON_LD = """
<html><head><title>Backend Engineer at Acme</title></head>
<body><main><h1>Backend Engineer</h1><p>Build things.</p></main></body></html>
"""


# ---------------------------------------------------------------------------
# _extract_identifier -- the unit that reads both shapes
# ---------------------------------------------------------------------------


def test_extract_identifier_reads_a_bare_string():
    assert _extract_identifier({"identifier": "REQ-4821"}) == "REQ-4821"


def test_extract_identifier_reads_a_property_value_object():
    assert (
        _extract_identifier({"identifier": {"@type": "PropertyValue", "name": "req", "value": "REQ-4821"}})
        == "REQ-4821"
    )


def test_extract_identifier_reads_the_first_usable_value_in_a_list():
    """Some boards emit a list of PropertyValue objects, one per id scheme."""
    assert (
        _extract_identifier(
            {
                "identifier": [
                    {"@type": "PropertyValue", "name": "internal", "value": ""},
                    {"@type": "PropertyValue", "name": "req", "value": "REQ-9911"},
                ]
            }
        )
        == "REQ-9911"
    )


def test_extract_identifier_returns_none_when_absent():
    assert _extract_identifier({"title": "Backend Engineer"}) is None


def test_extract_identifier_returns_none_for_a_property_value_with_no_value():
    assert _extract_identifier({"identifier": {"@type": "PropertyValue", "name": "req"}}) is None


# ---------------------------------------------------------------------------
# extract_posting_from_html -- the identifier survives the full extraction path
# ---------------------------------------------------------------------------


def test_extract_posting_from_html_carries_a_string_identifier():
    html = _html_with_json_ld('"REQ-4821"')

    posting = extract_posting_from_html("https://careers.example.com/jobs/backend", html)

    assert posting.identifier == "REQ-4821"


def test_extract_posting_from_html_carries_a_property_value_identifier():
    html = _html_with_json_ld('{"@type": "PropertyValue", "name": "req", "value": "REQ-7777"}')

    posting = extract_posting_from_html("https://careers.example.com/jobs/backend", html)

    assert posting.identifier == "REQ-7777"


def test_extract_posting_from_html_has_no_identifier_when_json_ld_omits_it():
    posting = extract_posting_from_html("https://careers.example.com/jobs/backend", _HTML_NO_IDENTIFIER)

    assert posting.identifier is None


def test_extract_posting_from_html_with_no_json_ld_at_all_has_no_identifier():
    posting = extract_posting_from_html("https://careers.example.com/jobs/backend", _HTML_NO_JSON_LD)

    assert posting.identifier is None
    # Sanity: the rest of extraction still worked from plain HTML fallbacks --
    # a None identifier here is genuinely "no id", not a side effect of the
    # whole extraction having failed.
    assert posting.job_title
