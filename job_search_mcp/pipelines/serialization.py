"""Turning pipeline results into plain dicts.

One home, because a fit evaluation is rendered in more than one place, and
separate copies drift into different key sets.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def serialize_evaluation(evaluation: Any) -> Optional[Dict[str, Any]]:
    """A FitEvaluation as the API returns it."""
    if not evaluation:
        return None
    out = {
        "score": evaluation.score,
        "should_apply": evaluation.should_apply,
        "confidence": evaluation.confidence,
        "matching_areas": getattr(evaluation, "matching_areas", []) or [],
        "missing_areas": getattr(evaluation, "missing_areas", []) or [],
        "recommendations": getattr(evaluation, "recommendations", []) or [],
        "reasoning": getattr(evaluation, "reasoning", None),
    }
    # Only a session-path run has one: the code-built requirement check.
    report = getattr(evaluation, "requirement_report", None)
    if isinstance(report, dict) and report:
        out["requirement_report"] = report
    return out
