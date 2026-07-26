from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
import uuid
import logging
import json
from app.api.deps import get_db, get_classifier, get_groq_service
from app.database import models

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/chat")
async def chat_endpoint(
    session_id: str = Form(None),
    message: str = Form(""),
    image: UploadFile = File(None),
    db: Session = Depends(get_db),
    classifier = Depends(get_classifier),
    llm = Depends(get_groq_service)
):
    """
    Unified chat endpoint returning a Server-Sent Events (SSE) stream.
    - If `session_id` is missing, a new UUID session is generated immediately.
    - If an `image` is uploaded, classification is offloaded to a CPU thread pool.
    - Sends an initial 'metadata' event containing session details and image classification.
    - Streams subsequent chat tokens as 'message' events.
    - Commits user and assistant dialogue turns to SQLite asynchronously after the stream finishes.
    """
    # 1. Establish or find the session
    if not session_id:
        session_id = str(uuid.uuid4())
        session = models.ChatSession(id=session_id)
        db.add(session)
        db.commit()
        logger.info(f"Created new chat session: {session_id}")
    else:
        session = db.query(models.ChatSession).filter(models.ChatSession.id == session_id).first()
        if not session:
            logger.warning(f"Session not found: {session_id}")
            raise HTTPException(status_code=404, detail="Chat session not found")

    # 2. Process image classification in background thread pool to prevent blocking the event loop
    classification_label = None
    confidence = 0.0
    if image:
        if not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File uploaded is not a valid image.")
        
        try:
            image_bytes = await image.read()
            # Run prediction in a threadpool so CPU-heavy code doesn't freeze the async event loop
            classification_label, confidence = await run_in_threadpool(classifier.predict, image_bytes)
            logger.info(f"Image classified as '{classification_label}' with confidence {confidence:.2f}")
        except Exception as e:
            logger.error(f"Failed during image prediction: {e}")
            raise HTTPException(status_code=500, detail="Image classification pipeline failed.")

    # 3. Retrieve historical context for this session
    db_messages = (
        db.query(models.ChatMessage)
        .filter(models.ChatMessage.session_id == session_id)
        .order_by(models.ChatMessage.created_at.asc())
        .all()
    )
    history = [{"role": msg.role, "content": msg.content} for msg in db_messages]

    # 4. Construct context statement if classification succeeded
    context_str = None
    if classification_label:
        context_str = f"{classification_label} (confidence score: {confidence * 100:.1f}%)"

    user_stored_content = message if message else f"[Image Uploaded - Predicted: {classification_label}]"

    # 5. Define streaming generator
    async def event_generator():
        # First event: Metadata (session ID and classification results)
        meta_data = {
            "session_id": session_id,
            "classification": {
                "label": classification_label,
                "confidence": confidence
            } if classification_label else None
        }
        yield f"event: metadata\ndata: {json.dumps(meta_data)}\n\n"

        # Start streaming chat response from Groq
        full_reply = []
        try:
            user_message_to_send = message if message else "Please analyze this image."
            # Consume the generator stream
            for token in llm.generate_response_stream(
                user_message=user_message_to_send,
                history=history,
                analysis_context=context_str
            ):
                full_reply.append(token)
                yield f"event: message\ndata: {json.dumps({'delta': token})}\n\n"
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            yield f"event: error\ndata: {json.dumps({'detail': 'Streaming failed'})}\n\n"
            return

        # 6. Save current turns to database in a thread pool to avoid blocking the event loop
        def save_chat_to_db(sess_id, user_content, assistant_content):
            # Create a clean DB session for the background write
            from app.database.session import SessionLocal
            bg_db = SessionLocal()
            try:
                bg_db.add(models.ChatMessage(session_id=sess_id, role="user", content=user_content))
                bg_db.add(models.ChatMessage(session_id=sess_id, role="assistant", content=assistant_content))
                bg_db.commit()
                logger.info(f"Saved conversation exchange to DB for session {sess_id}")
            except Exception as write_err:
                logger.error(f"Failed to write chat history: {write_err}")
            finally:
                bg_db.close()

        await run_in_threadpool(save_chat_to_db, session_id, user_stored_content, "".join(full_reply))

    return StreamingResponse(event_generator(), media_type="text/event-stream")
