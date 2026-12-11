"""A failed fit evaluation must fail, not invent a score.

An unusable fit answer used to become 5/10 with confidence 0.5, which nothing
downstream could tell apart from a real 5/10. The agent must raise instead.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from job_search_mcp.agents.fit_evaluator_agent import FitEvaluatorAgent
from job_search_mcp.llm.pipeline import PipelineSuspended
from job_search_mcp.utils.exceptions import FitEvaluationUnavailable


def _resume(skills=("Python", "AWS")):
    resume = Mock()
    resume.raw_text = "Senior Software Engineer\nBuilt services in Python on AWS."
    resume.all_skills = list(skills)
    resume.total_experience_years = 7
    resume.job_titles = ["Senior Software Engineer"]
    resume.education = []
    return resume


def _jd(required=("Python",), preferred=("Kubernetes",)):
    jd = Mock()
    jd.required_skills = list(required)
    jd.preferred_skills = list(preferred)
    jd.min_experience_years = 5
    jd.job_title = "Staff Software Engineer"
    jd.company = "Example"
    jd.responsibilities = []
    jd.technologies = []
    jd.education_requirements = []
    return jd


def test_unreachable_provider_raises_instead_of_scoring_five():
    llm = Mock()
    llm.run_task = Mock(side_effect=RuntimeError("provider unreachable"))
    agent = FitEvaluatorAgent(llm)

    with pytest.raises(FitEvaluationUnavailable) as excinfo:
        agent.evaluate_fit(_resume(), _jd())

    assert "did not return a usable fit analysis" in str(excinfo.value)


def test_response_without_json_raises_rather_than_defaulting():
    llm = Mock()
    llm.invoke_with_retry = Mock(return_value="I cannot evaluate this posting.")
    agent = FitEvaluatorAgent(llm)

    with pytest.raises(FitEvaluationUnavailable):
        agent.evaluate_fit(_resume(), _jd())


def test_a_suspension_propagates_unwrapped_and_is_not_logged_as_an_error(monkeypatch):
    from job_search_mcp.agents import fit_evaluator_agent

    errors = []
    monkeypatch.setattr(fit_evaluator_agent.logger, "error", lambda *a, **k: errors.append(a))
    suspended = PipelineSuspended("waiting on a session completion")
    llm = Mock()
    llm.run_task = Mock(side_effect=suspended)
    agent = FitEvaluatorAgent(llm)

    with pytest.raises(PipelineSuspended) as excinfo:
        agent.evaluate_fit(_resume(), _jd())

    assert excinfo.value is suspended
    assert errors == []


def test_a_scored_response_still_comes_through():
    llm = Mock()
    llm.run_task = Mock(
        return_value={
            "fit_score": 8,
            "should_apply": True,
            "confidence": 0.9,
            "recommendations": [],
            "matching_areas": ["Python"],
            "missing_areas": [],
        }
    )
    agent = FitEvaluatorAgent(llm)

    evaluation = agent.evaluate_fit(_resume(), _jd())

    assert evaluation.score == 8
    assert evaluation.should_apply is True
    assert evaluation.confidence == 0.9
