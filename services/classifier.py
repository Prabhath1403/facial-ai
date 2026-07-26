"""
Classifier service — loads the EfficientNetV2-M checkpoint at startup and
provides prediction with a hard-coded escalation guard.

The escalation check lives HERE at the service level, so it cannot be bypassed
by anything upstream. This is deterministic backend code, NOT prompt-dependent.
"""

import torch
import torch.nn as nn
import timm
import logging
from config import settings
from schemas.classifier import ClassificationResult
from utils.image_preprocessing import preprocess_image

logger = logging.getLogger(__name__)


class SkinClassifier:
    def __init__(self, model_path: str, confidence_threshold: float, escalation_classes: list[str]):
        self.confidence_threshold = confidence_threshold
        self.escalation_classes = [c.lower() for c in escalation_classes]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initialising classifier on device: {self.device}")

        import os
        if not os.path.exists(model_path) and settings.HF_MODEL_REPO:
            print(f"📦 Model file '{model_path}' not found locally.")
            print(f"⬇️  Automatically downloading model from Hugging Face ({settings.HF_MODEL_REPO})... Please wait...")
            logger.info(f"Model file '{model_path}' not found locally. Downloading from Hugging Face: {settings.HF_MODEL_REPO}...")
            try:
                from huggingface_hub import hf_hub_download
                token = settings.HF_TOKEN.strip() if settings.HF_TOKEN and settings.HF_TOKEN.strip() else None
                downloaded_path = hf_hub_download(
                    repo_id=settings.HF_MODEL_REPO,
                    filename=settings.HF_MODEL_FILENAME,
                    token=token,
                )
                model_path = downloaded_path
                print(f"✅ Model downloaded successfully from Hugging Face!")
                logger.info(f"Downloaded model from Hugging Face to: {model_path}")
            except Exception as hf_err:
                print(f"❌ Failed to download model from Hugging Face: {hf_err}")
                logger.error(f"Failed to download model from Hugging Face: {hf_err}")

        # ── Load checkpoint ──────────────────────────────────────────────
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

        self.class_names = settings.MODEL_CLASSES
        num_classes = len(self.class_names)
        logger.info(f"Classes ({num_classes}): {self.class_names}")

        # ── Build architecture ───────────────────────────────────────────
        # Use timm to build the model structure matching the state_dict
        # The exact model name depends on what was used in training, assuming 'tf_efficientnetv2_m'
        # based on EfficientNetV2-M. If this fails, we might need 'efficientnetv2_m' or 'tf_efficientnetv2_m.in21k'
        model_name = "tf_efficientnetv2_m"
        logger.info(f"Building model architecture: {model_name}")
        
        try:
            self.model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        except Exception as e:
            logger.error(f"Failed to create timm model: {e}")
            raise

        # Apply dropout to the classifier if needed to match the state dict
        # In timm, dropout is often configured via the drop_rate parameter during creation,
        # but if we just need to load weights, creating it with the right num_classes is usually enough.
        
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError as e:
            logger.error(f"Error loading state_dict. The timm model name '{model_name}' might not match the trained architecture exactly.")
            raise

        self.model.to(self.device)
        self.model.eval()

        if self.device.type == "cpu":
            torch.set_num_threads(4)

        logger.info("Classifier loaded successfully.")

    def predict(self, image_bytes: bytes) -> ClassificationResult:
        """
        Run inference and apply the hard-coded escalation guard.

        Returns a ClassificationResult with `escalate=True` if:
          - The top class is in the escalation list (e.g. malignant), OR
          - The confidence is below the configured threshold.
        """
        tensor = preprocess_image(image_bytes).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.nn.functional.softmax(logits, dim=1)[0]

        all_probs = {name: round(probs[i].item(), 4) for i, name in enumerate(self.class_names)}
        confidence, idx = torch.max(probs, dim=0)
        label = self.class_names[idx.item()]
        conf = confidence.item()

        # ── HARD-CODED ESCALATION GUARD ──────────────────────────────────
        escalate = False
        escalation_reason = None

        if label.lower() in self.escalation_classes:
            escalate = True
            escalation_reason = (
                f"Our analysis detected a pattern consistent with '{label}'. "
                "This may indicate a serious medical concern that requires professional "
                "evaluation. Please consult a board-certified dermatologist in person — "
                "do not rely on an AI assessment for this type of condition."
            )
        elif conf < self.confidence_threshold:
            escalate = True
            escalation_reason = (
                f"Our analysis was inconclusive (confidence: {conf * 100:.1f}%, "
                f"threshold: {self.confidence_threshold * 100:.0f}%). "
                "We cannot make a reliable assessment from this image. "
                "Please consult a board-certified dermatologist for accurate diagnosis."
            )
        # ─────────────────────────────────────────────────────────────────

        return ClassificationResult(
            label=label,
            confidence=conf,
            all_probabilities=all_probs,
            escalate=escalate,
            escalation_reason=escalation_reason,
        )
