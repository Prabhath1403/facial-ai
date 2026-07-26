"""
Gemini API client wrapper — uses the google-genai SDK.

Implements the tool-calling request/response loop:
  1. Send message + conversation history + tool definitions to Gemini
  2. If Gemini responds with function_calls, execute the corresponding local function
  3. Append tool results to conversation and call Gemini again
  4. Repeat until Gemini returns a final text response (no more function_calls)

Tool implementations are imported from services/.
"""

import json
import logging
from google import genai
from google.genai import types
from config import settings
from services.system_prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# ── Tool declarations (Gemini function-calling format) ──────────────────────
TOOL_DECLARATIONS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="classify_skin_image",
            description=(
                "Classify a user-uploaded skin image using the local deep learning model. "
                "Call this whenever the user shares or references a photo of their skin. "
                "Returns the predicted condition label, confidence score, full probability "
                "distribution, and whether the case should be escalated to a dermatologist."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "image_id": types.Schema(
                        type="STRING",
                        description="The reference ID of the uploaded image to classify.",
                    ),
                },
                required=["image_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_products",
            description=(
                "Search the product catalog for skincare products suitable for a given "
                "skin condition. Only call this after classification or once you clearly "
                "understand the user's concern. Do NOT call this if the classification "
                "result has escalate=true."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "condition": types.Schema(
                        type="STRING",
                        description="The skin condition to search products for (e.g. 'acne', 'eczema').",
                    ),
                    "skin_type": types.Schema(
                        type="STRING",
                        description="Optional skin type filter (e.g. 'oily', 'dry', 'sensitive').",
                    ),
                },
                required=["condition"],
            ),
        ),
    ]
)


class GeminiClient:
    def __init__(self, classifier, max_tool_rounds: int = 5):
        """
        Args:
            classifier: SkinClassifier instance (injected at startup).
            max_tool_rounds: Safety cap on tool-call round trips to prevent infinite loops.
        """
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.model = settings.GEMINI_MODEL
        self.classifier = classifier
        self.max_tool_rounds = max_tool_rounds

        # Temporary image store keyed by image_id
        self._image_store: dict[str, bytes] = {}

    def store_image(self, image_id: str, image_bytes: bytes) -> None:
        """Store an uploaded image so tool calls can reference it by ID."""
        self._image_store[image_id] = image_bytes

    def _execute_tool(self, name: str, arguments: dict) -> str:
        """Execute a local tool function and return the result as a JSON string."""

        if name == "classify_skin_image":
            image_id = arguments.get("image_id", "")
            image_bytes = self._image_store.get(image_id)
            if not image_bytes:
                return json.dumps({"error": f"Image '{image_id}' not found. Ask the user to re-upload."})
            result = self.classifier.predict(image_bytes)
            return result.model_dump_json()

        elif name == "search_products":
            from services.products import search_products
            condition = arguments.get("condition", "")
            skin_type = arguments.get("skin_type")
            products = search_products(condition, skin_type)
            return json.dumps(products)

        else:
            return json.dumps({"error": f"Unknown tool: {name}"})

    @staticmethod
    def _convert_messages(messages: list[dict]) -> tuple[str | None, list[types.Content]]:
        """Convert OpenAI-style message dicts to Gemini Content objects.

        Returns:
            (system_instruction, contents) — system prompt is extracted separately
            because Gemini takes it via config, not as a message.
        """
        system_instruction = None
        contents: list[types.Content] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                system_instruction = content
            elif role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part(text=content)])
                )
            elif role == "assistant":
                contents.append(
                    types.Content(role="model", parts=[types.Part(text=content)])
                )
            # 'tool' role messages are only used internally within chat() rounds
            # and are never stored in conversation history, so we skip them here.

        return system_instruction, contents

    def chat(self, messages: list[dict]) -> str:
        """
        Send a conversation to Gemini and handle tool-calling loops.

        Args:
            messages: Full conversation history (OpenAI-style dicts with
                      role: system/user/assistant and content: str).

        Returns:
            The final assistant text response.
        """
        # Ensure system prompt is present
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

        system_instruction, contents = self._convert_messages(messages)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[TOOL_DECLARATIONS],
            temperature=0.3,
            max_output_tokens=1024,
        )

        import time

        for round_num in range(self.max_tool_rounds):
            response = None
            max_api_retries = 3
            for retry_attempt in range(max_api_retries):
                try:
                    response = self.client.models.generate_content(
                        model=self.model,
                        contents=contents,
                        config=config,
                    )
                    break
                except Exception as e:
                    err_str = str(e)
                    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        backoff = 2 ** (retry_attempt + 1)
                        logger.warning(f"Rate limit encountered (attempt {retry_attempt + 1}/{max_api_retries}). Retrying in {backoff}s...")
                        time.sleep(backoff)
                    else:
                        logger.error(f"Gemini API call failed (round {round_num}): {e}")
                        return (
                            "I'm having trouble connecting right now. "
                            "Please try again in a moment."
                        )

            if response is None:
                logger.error("Gemini API call rate limit retries exhausted.")
                return "The service is currently receiving high volume. Please wait a moment and try again."

            candidate = response.candidates[0]
            parts = candidate.content.parts

            # Separate function-call parts from text parts
            function_calls = [p for p in parts if p.function_call]

            if not function_calls:
                # No tool calls → final text response
                text_parts = [p.text for p in parts if p.text]
                return " ".join(text_parts) or ""

            # Append the model's response (with function_call parts) to contents
            contents.append(candidate.content)

            # Execute each function call and build response parts
            fn_response_parts: list[types.Part] = []
            for part in function_calls:
                fn_name = part.function_call.name
                fn_args = dict(part.function_call.args) if part.function_call.args else {}

                logger.info(f"Tool call: {fn_name}({fn_args})")
                result_str = self._execute_tool(fn_name, fn_args)
                logger.info(f"Tool result: {result_str[:200]}")

                # Parse result to dict for FunctionResponse
                try:
                    result_dict = json.loads(result_str)
                except json.JSONDecodeError:
                    result_dict = {"result": result_str}

                # Wrap lists in a dict (FunctionResponse.response must be a dict)
                if isinstance(result_dict, list):
                    result_dict = {"items": result_dict}

                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response=result_dict,
                    )
                )

            # Send all function responses back in a single user turn
            contents.append(types.Content(role="user", parts=fn_response_parts))

        # Exhausted tool rounds — force final response without tools
        logger.warning("Max tool rounds reached, forcing final response.")
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part(text="Please provide your final response based on the information gathered so far.")],
            )
        )
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                    max_output_tokens=1024,
                ),
            )
            text_parts = [p.text for p in response.candidates[0].content.parts if p.text]
            return " ".join(text_parts) or ""
        except Exception as e:
            logger.error(f"Gemini API final call failed: {e}")
            return "I'm sorry, I couldn't complete the request. Please try again."
