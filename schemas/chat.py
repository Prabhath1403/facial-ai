"""Pydantic schemas for chat request and response."""

from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    user_id: str = Field(..., description="Unique user or session identifier.")
    message: str = Field(default="", description="The user's text message.")
    image: Optional[str] = Field(
        default=None,
        description="Base64-encoded image string, or an image_id returned by /upload-image.",
    )


class ChatResponse(BaseModel):
    reply: str = Field(..., description="The assistant's text response.")
