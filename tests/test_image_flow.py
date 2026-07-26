"""
Integration tests for the image upload + classification tool-calling flow.
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from schemas.classifier import ClassificationResult
import base64

# Pre-import the submodules so patch() can resolve them
import services.classifier  # noqa: F401
import services.llm_client  # noqa: F401


@pytest.fixture
def client():
    with patch("services.classifier.SkinClassifier") as MockClassifier:
        mock_classifier = MagicMock()
        mock_classifier.class_names = ["acne", "eczema", "malignant"]
        mock_classifier.device = "cpu"
        mock_classifier.predict.return_value = ClassificationResult(
            label="acne",
            confidence=0.85,
            all_probabilities={"acne": 0.85, "eczema": 0.10, "malignant": 0.05},
            escalate=False,
            escalation_reason=None,
        )
        MockClassifier.return_value = mock_classifier

        with patch("services.llm_client.GeminiClient") as MockGemini:
            mock_gemini = MagicMock()
            mock_gemini.chat.return_value = "Based on the analysis, this looks like acne."
            mock_gemini.store_image = MagicMock()
            MockGemini.return_value = mock_gemini

            from main import app
            app.state.classifier = mock_classifier
            app.state.gemini_client = mock_gemini

            yield TestClient(app)


def test_chat_with_base64_image(client):
    # Create a tiny valid PNG (1x1 pixel)
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (1, 1), color="red").save(buf, format="PNG")
    b64_image = base64.b64encode(buf.getvalue()).decode()

    response = client.post("/api/v1/chat", json={
        "user_id": "test_user_img",
        "message": "What does this look like?",
        "image": b64_image,
    })
    assert response.status_code == 200
    assert "reply" in response.json()


def test_upload_image_endpoint(client):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color="blue").save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/api/v1/upload-image",
        files={"file": ("test.png", buf, "image/png")},
    )
    assert response.status_code == 200
    assert "image_id" in response.json()
