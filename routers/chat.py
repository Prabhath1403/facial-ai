"""POST /chat — accepts text + optional image, returns assistant reply."""

import base64
import uuid
import logging
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from schemas.chat import ChatRequest, ChatResponse
from services.conversation import conversation_store
from services.system_prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, request: Request):
    """
    Unified chat endpoint — both website and Android app call this.
    Accepts a text message and/or a base64-encoded image (or image_id from /upload-image).
    Returns the assistant's reply.
    """
    gemini = request.app.state.gemini_client

    # Handle image if provided
    image_id = None
    if req.image:
        # Check if it's an existing image_id (short UUID) or base64 data
        if len(req.image) < 50 and "-" in req.image:
            # Looks like an image_id from /upload-image
            image_id = req.image
        else:
            # Treat as base64
            try:
                image_bytes = base64.b64decode(req.image)
                image_id = str(uuid.uuid4())
                gemini.store_image(image_id, image_bytes)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {e}")

    # Build user message content
    user_content = req.message or ""
    if image_id:
        user_content += f"\n\n[User uploaded an image. Image reference ID: {image_id}]"

    if not user_content.strip():
        raise HTTPException(status_code=400, detail="Message or image is required.")

    # Append to conversation history
    conversation_store.append_message(req.user_id, "user", user_content)

    # Build full message list for Gemini
    history = conversation_store.get_history(req.user_id)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    # Call Gemini — offload to thread pool since tool calls may block
    reply = await run_in_threadpool(gemini.chat, messages)

    # Save assistant reply
    conversation_store.append_message(req.user_id, "assistant", reply)

    return ChatResponse(reply=reply)
