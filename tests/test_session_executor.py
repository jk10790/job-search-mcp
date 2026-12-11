"""Session execution for single-task calls.

`LLMService.prepare_task` renders a registered task exactly as `run_task`
would and stops -- no provider is ever invoked. `accept_completion` then
validates a completion the *caller's own model* produced against the specific
preparation it claims to answer, using a signed, expiring `prepare_token`
rather than trusting the caller's say-so.

These tests assert the whole module makes no network call, that rendering is
byte-identical to `run_task`'s path, that JSON extraction matches
`invoke_structured`'s tolerance exactly (because it is the same function), and
that a tampered, unknown, or expired token is rejected with a message naming
the specific problem.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest

from job_search_mcp.llm import session_executor
from job_search_mcp.llm.session_executor import (
    CompletionInvalid,
    accept_completion,
    prepare_task,
)
from job_search_mcp.llm.tasks import TaskError, get_task


# A representative set of variables for fit.evaluate's human template. Values
# are arbitrary; what matters is that every placeholder the template declares
# is supplied.
FIT_EVALUATE_VARS = dict(
    resume_excerpt="Jane Doe — Senior Backend Engineer. 8 years Python, Kafka, AWS.",
    skills_summary="Python, Kafka, AWS, Kubernetes",
    skills_count=12,
    experience_years=8,
    job_titles="Senior Backend Engineer, Staff Engineer",
    education="B.S. Computer Science",
    required_skills="Python, distributed systems, AWS",
    preferred_skills="Kafka, Kubernetes",
    required_experience_years=5,
    matching_summary="Python, AWS",
    missing_summary="Kubernetes",
    must_haves_block='M1: "Python"',
)

VALID_FIT_JSON = {
    "fit_score": 8,
    "should_apply": True,
    "confidence": 0.9,
    "recommendations": ["Emphasise Kafka experience"],
    "requirement_checks": [],
    "matching_areas": ["Python: resume shows 8 years"],
    "missing_areas": ["Kubernetes not mentioned"],
}


# ---------------------------------------------------------------------------
# prepare_task mirrors run_task's rendering exactly
# ---------------------------------------------------------------------------


def test_prepare_task_is_byte_identical_to_direct_render():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    task = get_task("fit.evaluate")
    messages = task.render(**FIT_EVALUATE_VARS)

    assert prepared.system == str(messages[0].content)
    assert prepared.human == str(messages[1].content)
    assert prepared.task_id == "fit.evaluate"
    assert prepared.tier == task.tier
    assert prepared.expects_json is True
    assert prepared.prepare_token


def test_prepare_task_schema_hint_is_the_prompts_own_trailing_shape():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    assert prepared.schema_hint
    assert '"fit_score"' in prepared.schema_hint
    assert '"should_apply"' in prepared.schema_hint
    # Only the shape, not the rule text that precedes it in the system prompt.
    assert "FIT EVALUATOR" not in prepared.schema_hint


def test_prepare_task_missing_variable_raises_same_error_as_run_task():
    incomplete_vars = dict(FIT_EVALUATE_VARS)
    del incomplete_vars["resume_excerpt"]

    with pytest.raises(TaskError) as prepare_exc:
        prepare_task("fit.evaluate", **incomplete_vars)

    # run_task raises by calling task.render(**variables) inline -- the exact
    # same call prepare_task makes internally.
    with pytest.raises(TaskError) as render_exc:
        get_task("fit.evaluate").render(**incomplete_vars)

    assert str(prepare_exc.value) == str(render_exc.value)


def test_prepared_task_to_dict_round_trips_every_field():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)
    as_dict = prepared.to_dict()

    assert as_dict == {
        "task_id": prepared.task_id,
        "tier": prepared.tier,
        "expects_json": prepared.expects_json,
        "system": prepared.system,
        "human": prepared.human,
        "schema_hint": prepared.schema_hint,
        "prepare_token": prepared.prepare_token,
    }


# ---------------------------------------------------------------------------
# accept_completion: JSON extraction
# ---------------------------------------------------------------------------


def test_accept_completion_on_valid_json_returns_the_parsed_dict():
    raw_text = json.dumps(VALID_FIT_JSON)


    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)
    accepted_result = accept_completion(prepared.prepare_token, raw_text)

    assert accepted_result == VALID_FIT_JSON


def test_accept_completion_tolerates_a_markdown_json_fence():
    fenced_text = f"Here you go:\n```json\n{json.dumps(VALID_FIT_JSON)}\n```\nHope that helps."


    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)
    accepted_result = accept_completion(prepared.prepare_token, fenced_text)

    assert accepted_result == VALID_FIT_JSON


def test_accept_completion_on_no_json_at_all_names_the_problem():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion(prepared.prepare_token, "I cannot evaluate this, sorry.")

    message = str(exc_info.value)
    assert "no JSON object found" in message
    assert "fit.evaluate" in message


def test_accept_completion_on_malformed_json_names_where_it_broke():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    # Trailing comma: a brace-delimited candidate is located, but it does not
    # parse -- this must be reported as a parse failure, not "no JSON found".
    broken_json = '{"fit_score": 8, "should_apply": true,}'

    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion(prepared.prepare_token, broken_json)

    message = str(exc_info.value)
    assert "malformed JSON" in message
    assert "line" in message and "column" in message


def test_accept_completion_names_a_missing_required_key():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    incomplete = dict(VALID_FIT_JSON)
    del incomplete["confidence"]

    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion(prepared.prepare_token, json.dumps(incomplete))

    assert "confidence" in str(exc_info.value)


def test_accept_completion_on_text_task_strips_and_returns_the_string():
    task = get_task("resume.humanize")
    assert not task.expects_json, "resume.humanize is expected to be a text task for this test to be meaningful"

    prepared = prepare_task("resume.humanize", original_resume="Jane Doe", tailored_resume="Jane Doe")

    result = accept_completion(prepared.prepare_token, "  hello world  \n")
    assert result == "hello world"


# ---------------------------------------------------------------------------
# Token integrity: tampered / unknown / expired
# ---------------------------------------------------------------------------


def test_accept_completion_rejects_a_token_with_an_altered_or_mistyped_signature():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)
    token_id, _, signature = prepared.prepare_token.partition(".")
    altered = signature[:-1] + ("A" if signature[-1] != "A" else "B")

    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion(f"{token_id}.{altered}", json.dumps(VALID_FIT_JSON))

    assert "signature" in str(exc_info.value)


def test_a_token_is_short_enough_to_retype():
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)
    assert len(prepared.prepare_token) <= 50


def test_accept_completion_rejects_an_unrecognised_token():
    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion("not-a-real-token", json.dumps(VALID_FIT_JSON))

    assert "not a recognised token" in str(exc_info.value)


def test_unrecognised_token_message_has_no_codec_noise():
    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion("\xff\xfe-not-a-token", json.dumps(VALID_FIT_JSON))

    assert "codec" not in str(exc_info.value)
    assert "utf-8" not in str(exc_info.value)


def test_accept_completion_rejects_an_expired_token(monkeypatch):
    monkeypatch.setattr(session_executor, "_TOKEN_TTL_SECONDS", -5)
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    with pytest.raises(CompletionInvalid) as exc_info:
        accept_completion(prepared.prepare_token, json.dumps(VALID_FIT_JSON))

    message = str(exc_info.value)
    assert "unknown or has expired" in message


# ---------------------------------------------------------------------------
# No network call, anywhere in this module
# ---------------------------------------------------------------------------


def test_prepare_and_accept_round_trip_makes_no_network_call():
    def _blow_up(*_args: Any, **_kwargs: Any):
        raise AssertionError("session_executor attempted to open a network socket")

    with patch("socket.socket", side_effect=_blow_up):
        prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)
        result = accept_completion(prepared.prepare_token, json.dumps(VALID_FIT_JSON))

    assert result == VALID_FIT_JSON


# ---------------------------------------------------------------------------
# Fallback secret: persisted once per installation, not re-derived each call
# ---------------------------------------------------------------------------


def test_secret_two_consecutive_calls_return_the_same_value(monkeypatch):
    # Start from a clean in-process memo so this exercises the store rather than a cached attr.
    monkeypatch.setattr(session_executor, "_secret_cache", None)

    first = session_executor._secret()
    second = session_executor._secret()

    assert first == second
    assert first  # non-empty


def test_secret_persists_across_a_simulated_process_restart(monkeypatch):
    monkeypatch.setattr(session_executor, "_secret_cache", None)

    minted = session_executor._secret()
    assert minted

    # Simulate a fresh process: clear the in-memory memo but leave the
    # on-disk cache-store row alone.
    monkeypatch.setattr(session_executor, "_secret_cache", None)
    reread = session_executor._secret()
    assert reread == minted

    # A token minted before the "restart" still verifies after it, because
    # the secret it was signed with is unchanged.
    prepared = prepare_task("fit.evaluate", **FIT_EVALUATE_VARS)

    monkeypatch.setattr(session_executor, "_secret_cache", None)
    result = accept_completion(prepared.prepare_token, json.dumps(VALID_FIT_JSON))
    assert result == VALID_FIT_JSON
