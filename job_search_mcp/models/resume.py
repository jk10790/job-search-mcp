"""The fit evaluation model."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class FitEvaluation(BaseModel):
    """Job fit evaluation model with structured output"""
    score: int = Field(..., ge=1, le=10, description="Fit score from 1-10")
    should_apply: bool = Field(..., description="Whether to apply")
    matching_areas: List[str] = Field(default_factory=list, description="Matching skills/areas")
    missing_areas: List[str] = Field(default_factory=list, description="Missing requirements")
    recommendations: List[str] = Field(default_factory=list, description="Recommendations")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Confidence in evaluation")
    reasoning: Optional[str] = Field(None, description="Reasoning behind the score")
    requirement_checks: List[Any] = Field(default_factory=list, description="The model's raw per-must-have verdicts (input to the report)")
    requirement_report: Optional[Dict[str, Any]] = Field(None, description="Code-built requirement check; session path only")
    
    def to_display_string(self) -> str:
        """Convert to human-readable string"""
        lines = [
            "=" * 60,
            "📊 FIT EVALUATION RESULT",
            "=" * 60,
            f"Fit Score: {self.score}/10",
            f"Should Apply: {'✅ Yes' if self.should_apply else '❌ No'}",
            f"Confidence: {self.confidence:.0%}",
            "",
            "Top Matching Areas:",
            *[f"  ✅ {area}" for area in self.matching_areas],
            "",
            "Missing or Unclear Areas:",
            *[f"  ❌ {area}" for area in self.missing_areas],
            "",
            "Recommendations:",
            *[f"  💡 {rec}" for rec in self.recommendations],
        ]
        if self.reasoning:
            lines.extend([
                "",
                "Reasoning:",
                f"  {self.reasoning}"
            ])
        lines.append("=" * 60)
        return "\n".join(lines)
