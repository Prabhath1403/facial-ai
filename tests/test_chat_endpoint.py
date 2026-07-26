"""
Integration tests for the /chat endpoint.

Uses FastAPI's TestClient to hit the endpoint without a running server.
Mocks the Gemini API to avoid real API calls during testing.
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# Pre-import the submodules so patch() can resolve them
import services.classifier  # noqa: F401
import services.llm_client  # noqa: F401


@pytest.fixture
def client():
    """Create a test client with mocked classifier and Gemini client."""
    # Patch classifier loading to avoid needing the real model file
    with patch("services.classifier.SkinClassifier") as MockClassifier:
        mock_classifier = MagicMock()
        mock_classifier.class_names = ["acne", "eczema", "malignant"]
        mock_classifier.device = "cpu"
        MockClassifier.return_value = mock_classifier

        with patch("services.llm_client.GeminiClient") as MockGemini:
            mock_gemini = MagicMock()
            mock_gemini.chat.return_value = "I can help with your skincare concern!"
            MockGemini.return_value = mock_gemini

            from main import app
            app.state.classifier = mock_classifier
            app.state.gemini_client = mock_gemini

            yield TestClient(app)


def test_chat_text_only(client):
    response = client.post("/api/v1/chat", json={
        "user_id": "test_user_1",
        "message": "I have some redness on my cheeks",
    })
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert len(data["reply"]) > 0


def test_chat_empty_message_and_no_image(client):
    response = client.post("/api/v1/chat", json={
        "user_id": "test_user_2",
        "message": "",
    })
    assert response.status_code == 400


def test_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
