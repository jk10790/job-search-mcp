"""Typed contexts for the fit and tailor pipelines.

The workflow this replaces passed one thirty-field result object through every
stage, so no stage could tell which fields were its inputs and which merely
happened to be set. Here each pipeline has a context holding only what its own
steps read and write, and the request that produced it.

`FitContext` is deliberately the smaller of the two and is not a base class of
the tailoring one: evaluating a role is the cheap, high-volume path, and it
should not carry -- or be tempted to populate -- the fields tailoring needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FitRequest:
    """What the caller asks for when evaluating one role."""

    jd_text: str
    company: str = ""
    job_title: str = ""
    job_url: Optional[str] = None
    resume_text: Optional[str] = None
    local_user_id: Optional[int] = None
    discovered_role_id: Optional[int] = None


@dataclass
class TailorRequest(FitRequest):
    """Everything the tailoring pipeline accepts beyond a fit evaluation."""

    intensity: Optional[str] = None
    sections_to_tailor: Optional[List[str]] = None
    preserve_sections: Optional[List[str]] = None
    protected_entry_texts: Optional[List[str]] = None
    target_entry_text: Optional[str] = None
    refinement_feedback: Optional[str] = None
    revert_target_entry: bool = False
    track_application: bool = True


@dataclass
class FitContext:
    """State carried through the evaluate-fit pipeline."""

    request: FitRequest
    services: "PipelineServices"

    resume_text: Optional[str] = None
    parsed_resume: Optional[Any] = None
    analyzed_jd: Optional[Any] = None
    evaluation: Optional[Any] = None
    coverage_rejections: int = 0  # session path: how many times the must-have list was sent back for coverage

@dataclass
class TailorContext:
    """State carried through the tailoring pipeline."""

    request: TailorRequest
    services: "PipelineServices"

    resume_text: Optional[str] = None
    original_resume_text: Optional[str] = None
    parsed_resume: Optional[Any] = None
    analyzed_jd: Optional[Any] = None
    evaluation: Optional[Any] = None
    coverage_rejections: int = 0

    tailored_resume: Optional[str] = None
    current_draft_text: Optional[str] = None
    validation: Optional[Any] = None

    application_id: Optional[int] = None

@dataclass
class PipelineServices:
    """Collaborators the steps need, constructed once per run.

    Bundling them keeps step functions to a single argument and keeps the
    agents out of module-level state, so a test can substitute any one of them.
    """

    llm_service: Any = None

    _agents: Dict[str, Any] = field(default_factory=dict, repr=False)

    def agent(self, name: str) -> Any:
        """Lazily build and memoise one agent by name.

        Lazy because the evaluate-fit path should not pay to construct the
        tailoring, humanising and scoring agents it never calls.
        """
        if name in self._agents:
            return self._agents[name]

        if name == "resume_parser":
            from ..agents.resume_parser_agent import ResumeParserAgent

            agent = ResumeParserAgent(self.llm_service)
        elif name == "jd_analyzer":
            from ..agents.jd_analyzer_agent import JDAnalyzerAgent

            agent = JDAnalyzerAgent(self.llm_service)
        elif name == "fit_evaluator":
            from ..agents.fit_evaluator_agent import FitEvaluatorAgent

            agent = FitEvaluatorAgent(self.llm_service)
        elif name == "resume_tailor":
            from ..agents.resume_tailor_agent import ResumeTailorAgent

            agent = ResumeTailorAgent(self.llm_service)
        elif name == "humanizer":
            from ..agents.resume_humanizer_agent import ResumeHumanizerAgent

            agent = ResumeHumanizerAgent(self.llm_service)
        else:
            raise KeyError(f"Unknown pipeline collaborator '{name}'")

        self._agents[name] = agent
        return agent
