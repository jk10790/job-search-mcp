"""
Unit tests for data models.
"""

import pytest
from job_search_mcp.models.resume import FitEvaluation


class TestFitEvaluation:
    """Tests for FitEvaluation model"""
    
    def test_fit_evaluation_creation(self):
        """Test creating a fit evaluation"""
        evaluation = FitEvaluation(
            score=8,
            should_apply=True,
            matching_areas=["Python", "AWS"],
            missing_areas=["Kubernetes"],
            recommendations=["Learn Kubernetes"]
        )
        assert evaluation.score == 8
        assert evaluation.should_apply is True
        assert len(evaluation.matching_areas) == 2
    
    def test_fit_evaluation_score_validation(self):
        """Test score validation"""
        with pytest.raises(ValueError):
            FitEvaluation(score=11, should_apply=True)  # Too high
        
        with pytest.raises(ValueError):
            FitEvaluation(score=0, should_apply=True)  # Too low
    
    def test_fit_evaluation_display_string(self):
        """Test display string generation"""
        evaluation = FitEvaluation(
            score=7,
            should_apply=True,
            matching_areas=["Python"],
            missing_areas=["Docker"],
            recommendations=["Learn Docker"]
        )
        display = evaluation.to_display_string()
        assert "7/10" in display
        assert "✅ Yes" in display
        assert "Python" in display
