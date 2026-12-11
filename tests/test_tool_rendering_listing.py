from __future__ import annotations

from job_search_mcp import tool_rendering


def test_listing_stays_compact_and_keeps_the_id_for_follow_up():
    """The whole point of the server is not spending tokens on the feed, so a
    listing is one line per role plus facts — never the job description."""
    rendered = tool_rendering.render_role_list(
        [
            {
                "id": 423,
                "company": "Temporal",
                "job_title": "Staff Software Engineer",
                "remote_mode": "remote",
                "posted_label": "5 days ago",
                "compensation": "$169,600 - $278,250",
                "location": "United States",
                "raw_text": "x" * 5000,
                "possible_blockers": [],
            }
        ],
        "active roles",
    )

    assert "[role_id 423]" in rendered
    assert "$169,600 - $278,250" in rendered
    assert "xxxx" not in rendered
    assert len(rendered) < 300


def test_blockers_are_surfaced_in_the_listing():
    rendered = tool_rendering.render_role_list(
        [{"id": 1, "company": "C", "job_title": "T", "possible_blockers": ["location not verified"]}],
        "active roles",
    )

    assert "blockers: location not verified" in rendered


def test_empty_listing_says_so():
    assert tool_rendering.render_role_list([], "shortlisted roles") == "shortlisted roles: none."
