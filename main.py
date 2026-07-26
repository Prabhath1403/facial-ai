"""
FastAPI entrypoint — mounts routers, loads resources at startup.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from config import settings
from services.classifier import SkinClassifier
from services.llm_client import GeminiClient
from routers.chat import router as chat_router
from routers.upload import router as upload_router
from routers.health import router as health_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy resources once at startup, clean up on shutdown."""

    # 1. Load classifier
    logger.info("Loading EfficientNetV2-M classifier...")
    classifier = None
    try:
        classifier = SkinClassifier(
            model_path=settings.MODEL_PATH,
            confidence_threshold=settings.CONFIDENCE_THRESHOLD,
            escalation_classes=settings.ESCALATION_CLASSES,
        )
        app.state.classifier = classifier
    except Exception as e:
        logger.error(f"Failed to load classifier: {e}")
        app.state.classifier = None
        classifier = None

    # 2. Initialise Gemini client (inject classifier for tool calls)
    logger.info("Initialising Gemini API client...")
    app.state.gemini_client = GeminiClient(classifier=classifier)

    yield

    logger.info("Server shutting down.")


from utils.rate_limiter import RateLimitMiddleware

app = FastAPI(
    title="AuraDerm — Skincare Diagnosis Chatbot Backend",
    description=(
        "FastAPI backend combining EfficientNetV2-M skin classification "
        "with Grok LLM tool-calling for skincare product recommendations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    RateLimitMiddleware,
    max_requests=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
    window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(chat_router, prefix="/api/v1", tags=["Chat"])
app.include_router(upload_router, prefix="/api/v1", tags=["Upload"])
app.include_router(health_router, prefix="/api/v1", tags=["Health"])

if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
