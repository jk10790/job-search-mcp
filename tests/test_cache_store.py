import uuid

import pytest

from job_search_mcp.storage.cache_store import SQLiteCacheStore
from job_search_mcp.utils.agent_cache import AgentCache


def test_sqlite_cache_store_put_get_and_namespace_delete():
    store = SQLiteCacheStore()
    store.delete_namespace("test_namespace")

    store.put(
        "test_namespace",
        "entry1",
        {"value": 123},
    )

    assert store.get("test_namespace", "entry1") == {"value": 123}

    store.delete_namespace("test_namespace")
    assert store.get("test_namespace", "entry1") is None


def test_agent_cache_round_trip():
    cache = AgentCache()

    nonce = uuid.uuid4().hex
    resume_text = f"Jane Doe\nPython AWS {nonce}"
    jd_text = f"Need Python and AWS {nonce}"
    parsed = {"all_skills": ["Python", "AWS"]}
    analyzed = {"required_skills": ["Python", "AWS"]}

    cache.set_parsed_resume(resume_text, parsed)
    cache.set_analyzed_jd(jd_text, analyzed)
    cache.set_tailored_result(resume_text, jd_text, "tailored output", intensity="medium")

    assert cache.get_parsed_resume(resume_text) == parsed
    assert cache.get_analyzed_jd(jd_text) == analyzed
    assert cache.get_tailored_result(resume_text, jd_text, intensity="medium") == "tailored output"


# --- tailored-result cache: who and what the draft was built from is in the key ---


def _tailored_cache():
    import uuid

    from job_search_mcp.utils.agent_cache import AgentCache

    return AgentCache(), f"resume {uuid.uuid4().hex}", f"jd {uuid.uuid4().hex}"


def test_tailored_cache_hits_on_identical_inputs_and_fingerprint():
    cache, resume, jd = _tailored_cache()
    cache.set_tailored_result(resume, jd, "draft", intensity="medium", context_fingerprint="u1|facts|brief")
    assert cache.get_tailored_result(resume, jd, intensity="medium", context_fingerprint="u1|facts|brief") == "draft"


@pytest.mark.parametrize(
    "other", ["u2|facts|brief", "u1|MORE facts|brief", "u1|facts|other brief", None]
)
def test_tailored_cache_misses_for_another_user_fact_brief_or_none(other):
    cache, resume, jd = _tailored_cache()
    cache.set_tailored_result(resume, jd, "draft", context_fingerprint="u1|facts|brief")
    assert cache.get_tailored_result(resume, jd, context_fingerprint=other) is None


def test_tailored_cache_misses_when_preserve_sections_differ():
    cache, resume, jd = _tailored_cache()
    cache.set_tailored_result(resume, jd, "draft", preserve_sections=["education"], context_fingerprint="x")
    assert cache.get_tailored_result(resume, jd, preserve_sections=None, context_fingerprint="x") is None
    assert cache.get_tailored_result(resume, jd, preserve_sections=["education"], context_fingerprint="x") == "draft"


def test_an_entry_in_the_old_key_format_is_never_hit():
    cache, resume, jd = _tailored_cache()
    new_key = cache._tailoring_cache_key(resume, jd, "medium", None, None)
    old_key = new_key.split("_", 1)[1].rsplit("_", 2)[0]  # the pre-version, pre-fingerprint shape
    cache.cache_store.put(cache.TAILORED_RESUME_NAMESPACE, old_key, {"tailored_text": "STALE BAD DRAFT"})
    assert cache.get_tailored_result(resume, jd, intensity="medium") is None
    assert cache.get_tailored_result(resume, jd, intensity="medium", context_fingerprint="") is None


def test_step_fingerprint_changes_with_the_user():
    from job_search_mcp.pipelines.context import PipelineServices, TailorContext, TailorRequest
    from job_search_mcp.pipelines.steps import _tailoring_fingerprint

    def fp(user):
        ctx = TailorContext(request=TailorRequest(jd_text="j", local_user_id=user), services=PipelineServices())
        return _tailoring_fingerprint(ctx)

    assert fp(1) == fp(1)
    assert fp(1) != fp(2)
