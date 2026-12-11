"""Validating a tailored resume against its source.

The deterministic checks in `rules.py` catch fabricated numbers and unsupported
skills with no model call, so they run every time. `tailoring_validation_mode`
`off` skips validation.
"""

from __future__ import annotations

from typing import Any, List, Optional

from ..config import settings
from ..models.agent_models import ResumeValidation, ValidationIssue
from . import rules

__all__ = ["validate_tailored_resume", "rules"]


def validate_tailored_resume(
    *,
    original_resume: str,
    tailored_resume: str,
    jd_text: str = "",
    analyzed_jd: Optional[Any] = None,
    mode: Optional[str] = None,
) -> ResumeValidation:
    """Check a tailored resume and report what is wrong with it."""
    mode = (mode or settings.tailoring_validation_mode or "rules").strip().lower()
    if mode == "off":
        return ResumeValidation(quality_score=100, is_valid=True, issues=[])

    jd_skills = list(getattr(analyzed_jd, "required_skills", None) or []) + list(
        getattr(analyzed_jd, "preferred_skills", None) or []
    )

    issues: List[ValidationIssue] = []
    issues.extend(rules.check_structure(tailored_resume))
    issues.extend(rules.check_jd_leakage(tailored_resume, jd_text))
    issues.extend(rules.check_experience_years(original_resume, tailored_resume))

    metric_issues, provenance = rules.check_metric_provenance(original_resume, tailored_resume)
    issues.extend(metric_issues)

    # Worded scale claims are the same defect without digits, so they join the
    # flagged list the grounding pass acts on.
    scale_issues, scale_phrases = rules.check_scale_claims(original_resume, tailored_resume)
    issues.extend(scale_issues)
    if scale_phrases:
        provenance["flagged"] = sorted(set(provenance.get("flagged", []) + scale_phrases))

    issues.extend(
        rules.check_skill_authenticity(
            original_resume,
            tailored_resume,
            jd_skills=jd_skills,
        )
    )

    issues.extend(rules.check_voice_drift(original_resume, tailored_resume))

    word_count = len((tailored_resume or "").split())
    return ResumeValidation(
        quality_score=rules.quality_score(issues),
        is_valid=not rules.has_errors(issues),
        issues=issues,
        recommendations=[issue.suggestion for issue in issues if issue.suggestion],
        metric_provenance=provenance,
        length_check={
            "word_count": word_count,
            "char_count": len(tailored_resume or ""),
            "is_reasonable": settings.resume_recommended_min_words
            <= word_count
            <= settings.resume_recommended_max_words,
            "recommended_range": (
                f"{settings.resume_recommended_min_words}-{settings.resume_recommended_max_words} words"
            ),
        },
    )
