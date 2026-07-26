"""POST /upload-image — separate image upload endpoint."""

import uuid
import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, Request

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/upload-image")
async def upload_image(request: Request, file: UploadFile = File(...)):
    """
    Upload an image separately and receive an image_id.
    The frontend can then pass this image_id in subsequent /chat requests.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, etc.).")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    image_id = str(uuid.uuid4())
    request.app.state.gemini_client.store_image(image_id, image_bytes)

    logger.info(f"Image uploaded: {image_id} ({len(image_bytes)} bytes)")
    return {"image_id": image_id}
