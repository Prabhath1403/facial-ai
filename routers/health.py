"""GET /health — basic health check."""

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
async def health_check(request: Request):
    """Confirms the server is running and the classifier is loaded."""
    classifier = request.app.state.classifier
    return {
        "status": "healthy",
        "model_loaded": classifier is not None,
        "classes": classifier.class_names if classifier else [],
        "device": str(classifier.device) if classifier else "unknown",
    }
