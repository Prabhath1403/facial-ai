from fastapi import APIRouter, Depends
from app.api.deps import get_classifier

router = APIRouter()

@router.get("/health")
async def health_check(classifier = Depends(get_classifier)):
    """
    Returns the status of the server and model configuration details.
    """
    return {
        "status": "healthy",
        "device": str(classifier.device),
        "model_loaded": classifier.model is not None,
        "classes_supported": len(classifier.class_names)
    }
