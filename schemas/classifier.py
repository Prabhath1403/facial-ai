"""Pydantic schema for classifier output."""

from pydantic import BaseModel, Field


class ClassificationResult(BaseModel):
    label: str = Field(..., description="Top predicted class name.")
    confidence: float = Field(..., description="Confidence score of the top prediction (0–1).")
    all_probabilities: dict[str, float] = Field(
        ..., description="Probability for every class in the model."
    )
    escalate: bool = Field(
        ...,
        description="True if the result triggers a safety escalation "
        "(malignant class or low confidence).",
    )
    escalation_reason: str | None = Field(
        default=None,
        description="Human-readable reason for escalation, if escalate is True.",
    )
