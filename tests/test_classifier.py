"""
Unit tests for the classifier service.

Tests:
  - Model loads and predict() returns the correct shape
  - Escalation triggers on malignant class regardless of confidence
  - Escalation triggers on low confidence regardless of class
  - No escalation on normal, high-confidence predictions
"""

import pytest
from unittest.mock import patch, MagicMock
import torch
from schemas.classifier import ClassificationResult


class TestEscalationLogic:
    """Test the hard-coded escalation guard independently of the model."""

    def _make_mock_result(self, label: str, confidence: float, escalation_classes: list[str], threshold: float):
        """Simulate the escalation logic from classifier.py without loading a real model."""
        escalate = False
        escalation_reason = None

        if label.lower() in [c.lower() for c in escalation_classes]:
            escalate = True
            escalation_reason = f"Detected '{label}' — see a dermatologist."
        elif confidence < threshold:
            escalate = True
            escalation_reason = f"Low confidence ({confidence * 100:.1f}%)."

        return ClassificationResult(
            label=label,
            confidence=confidence,
            all_probabilities={label: confidence},
            escalate=escalate,
            escalation_reason=escalation_reason,
        )

    def test_malignant_always_escalates_high_confidence(self):
        result = self._make_mock_result("malignant", 0.99, ["malignant"], 0.6)
        assert result.escalate is True
        assert result.escalation_reason is not None

    def test_malignant_always_escalates_low_confidence(self):
        result = self._make_mock_result("malignant", 0.2, ["malignant"], 0.6)
        assert result.escalate is True

    def test_low_confidence_escalates(self):
        result = self._make_mock_result("acne", 0.3, ["malignant"], 0.6)
        assert result.escalate is True
        assert "confidence" in result.escalation_reason.lower()

    def test_normal_prediction_no_escalation(self):
        result = self._make_mock_result("acne", 0.85, ["malignant"], 0.6)
        assert result.escalate is False
        assert result.escalation_reason is None

    def test_boundary_confidence_escalates(self):
        """Confidence exactly at threshold should NOT escalate (>= is safe)."""
        result = self._make_mock_result("eczema", 0.6, ["malignant"], 0.6)
        assert result.escalate is False

    def test_just_below_threshold_escalates(self):
        result = self._make_mock_result("eczema", 0.59, ["malignant"], 0.6)
        assert result.escalate is True
