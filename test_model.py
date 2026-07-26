"""
Quick standalone model test — no LLM, no server.
Loads best_model.pth and runs inference on test.webp.
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from config import settings
from services.classifier import SkinClassifier

def main():
    print("=" * 60)
    print("  Model Test — Classifier Only (no LLM)")
    print("=" * 60)

    # 1. Load classifier
    print(f"\n[1] Loading model from: {settings.MODEL_PATH}")
    print(f"    Confidence threshold: {settings.CONFIDENCE_THRESHOLD}")
    print(f"    Escalation classes: {settings.ESCALATION_CLASSES}")

    try:
        classifier = SkinClassifier(
            model_path=settings.MODEL_PATH,
            confidence_threshold=settings.CONFIDENCE_THRESHOLD,
            escalation_classes=settings.ESCALATION_CLASSES,
        )
    except Exception as e:
        print(f"\n    FAILED to load model: {e}")
        sys.exit(1)

    print(f"    Device: {classifier.device}")
    print(f"    Classes ({len(classifier.class_names)}): {classifier.class_names}")

    # 2. Read test image
    image_path = os.path.join(os.path.dirname(__file__), "test.webp")
    print(f"\n[2] Reading test image: {image_path}")

    with open(image_path, "rb") as f:
        image_bytes = f.read()
    print(f"    Image size: {len(image_bytes)} bytes")

    # 3. Run prediction
    print("\n[3] Running inference...")
    result = classifier.predict(image_bytes)

    print(f"\n{'=' * 60}")
    print(f"  RESULT")
    print(f"{'=' * 60}")
    print(f"  Predicted label : {result.label}")
    print(f"  Confidence      : {result.confidence * 100:.2f}%")
    print(f"  Escalate        : {result.escalate}")
    if result.escalation_reason:
        print(f"  Escalation reason: {result.escalation_reason}")

    print(f"\n  All probabilities:")
    # Sort by probability descending
    sorted_probs = sorted(result.all_probabilities.items(), key=lambda x: x[1], reverse=True)
    for name, prob in sorted_probs:
        bar = "█" * int(prob * 40)
        print(f"    {name:50s} {prob*100:6.2f}% {bar}")

    print(f"\n{'=' * 60}")
    if result.escalate:
        print("  ⚠  ESCALATION TRIGGERED — would refer to dermatologist")
    else:
        print("  ✓  Normal prediction — product search would proceed")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
