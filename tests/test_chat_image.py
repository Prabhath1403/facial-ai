import base64
from pathlib import Path

import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from main import app  # import the singleton app at module level

# Path to the test image relative to project root
TEST_IMAGE_PATH = Path(__file__).parent.parent / "test.webp"
assert TEST_IMAGE_PATH.is_file(), f"Test image not found at {TEST_IMAGE_PATH}"
with open(TEST_IMAGE_PATH, "rb") as f:
    image_bytes = f.read()
image_b64 = base64.b64encode(image_bytes).decode("utf-8")


@pytest.fixture
def client():
    """Create a FastAPI TestClient with the classifier and Gemini client mocked.

    Saves and restores app.state so mocks from other test modules don't leak.
    """
    # Save original state
    orig_classifier = getattr(app.state, "classifier", None)
    orig_gemini = getattr(app.state, "gemini_client", None)

    mock_classifier = MagicMock()
    mock_classifier.class_names = ["acne", "eczema", "melanoma"]
    mock_classifier.device = "cpu"
    mock_classifier.predict.return_value = MagicMock(
        label="acne",
        confidence=0.92,
        escalate=False,
        escalation_reason=None,
        all_probabilities={"acne": 0.92, "eczema": 0.05, "melanoma": 0.03},
    )

    mock_gemini = MagicMock()
    mock_gemini.chat.return_value = (
        "Based on the image, this looks consistent with acne. "
        "I'd recommend a gentle skin care routine."
    )

    app.state.classifier = mock_classifier
    app.state.gemini_client = mock_gemini

    with TestClient(app) as c:
        # Re-apply mocks AFTER lifespan runs (lifespan overwrites app.state)
        app.state.classifier = mock_classifier
        app.state.gemini_client = mock_gemini
        yield c

    # Restore original state
    app.state.classifier = orig_classifier
    app.state.gemini_client = orig_gemini


def test_chat_with_image(client: TestClient):
    """Send a chat request that includes a base64-encoded image.

    The endpoint should store the image, invoke the mocked classifier via the
    Grok tool-calling loop, and return the mocked reply.
    """
    payload = {
        "user_id": "test_user_img",
        "message": "Please analyse this skin photo.",
        "image": image_b64,
    }
    response = client.post("/api/v1/chat", json=payload)
    assert response.status_code == 200, f"Unexpected status {response.status_code}: {response.text}"
    data = response.json()
    assert "reply" in data, "Response missing 'reply' field"
    assert data["reply"].strip(), "Empty reply from assistant"
    # Verify that the mocked reply is returned
    assert "acne" in data["reply"].lower(), "Reply does not contain expected classification"

