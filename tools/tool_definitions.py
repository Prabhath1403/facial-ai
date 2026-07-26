"""
Tool schema definitions for Gemini function-calling.

NOTE: The actual FunctionDeclaration objects used by the Gemini SDK are now
defined directly in services/llm_client.py (as TOOL_DECLARATIONS) because
the google-genai SDK uses its own typed objects rather than plain dicts.

This file is kept for reference / documentation of the tool schemas.
"""

# Reference-only — the live definitions are in services/llm_client.py
TOOL_SCHEMAS = [
    {
        "name": "classify_skin_image",
        "description": (
            "Classify a user-uploaded skin image using the local deep learning model. "
            "Call this whenever the user shares or references a photo of their skin. "
            "Returns the predicted condition label, confidence score, full probability "
            "distribution, and whether the case should be escalated to a dermatologist."
        ),
        "parameters": {
            "image_id": {
                "type": "string",
                "description": "The reference ID of the uploaded image to classify.",
            }
        },
        "required": ["image_id"],
    },
    {
        "name": "search_products",
        "description": (
            "Search the product catalog for skincare products suitable for a given "
            "skin condition. Only call this after classification or once you clearly "
            "understand the user's concern. Do NOT call this if the classification "
            "result has escalate=true."
        ),
        "parameters": {
            "condition": {
                "type": "string",
                "description": "The skin condition to search products for (e.g. 'acne', 'eczema').",
            },
            "skin_type": {
                "type": "string",
                "description": "Optional skin type filter (e.g. 'oily', 'dry', 'sensitive').",
            },
        },
        "required": ["condition"],
    },
]
