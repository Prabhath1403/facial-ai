from groq import Groq
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

class GroqService:
    def __init__(self, api_key: str):
        self.api_key = api_key
        # If API key is placeholder, log a warning instead of crashing
        if not api_key or "your_actual_key" in api_key:
            logger.warning("GROQ_API_KEY is not set or is still a placeholder! LLM calls will fail.")
            self.client = None
        else:
            self.client = Groq(api_key=api_key)
        
    def generate_response_stream(
        self, 
        user_message: str, 
        history: List[Dict[str, str]], 
        analysis_context: str = None,
        model_name: str = "llama3-70b-8192"
    ):
        if not self.client:
            yield (
                "[AuraDerm Assistant Mode - Key Missing]\n"
                "Please configure your GROQ_API_KEY in the `.env` file to start chatting. "
                f"For your reference, image classification context is: {analysis_context}."
            )
            return

        # 1. Build the system prompt
        system_prompt = (
            "You are AuraDerm, an expert dermatological AI assistant. Your role is to help users understand "
            "potential skin conditions, suggest over-the-counter care routines, and offer helpful, supportive advice.\n\n"
            "CRITICAL MEDICAL RULES:\n"
            "1. ALWAYS output a visible medical disclaimer stating that you are an AI assistant, not a doctor. Suggest consulting a board-certified dermatologist.\n"
            "2. Never prescribe or guarantee prescription-only medications.\n"
            "3. If the user presents symptoms of severity (bleeding, rapid spreading, severe pain, yellow pus), "
            "strongly urge them to seek immediate medical attention.\n"
            "4. Be friendly, empathetic, and clear."
        )
        
        # 2. Inject image classification context if available
        if analysis_context:
            system_prompt += (
                f"\n\nIMAGE ANALYSIS CONTEXT:\n"
                f"The user has uploaded a photo. Our image analysis model indicates that the condition matches "
                f"'{analysis_context}'. Keep this classification in mind while chatting, explain what it is generally, "
                f"but explain that this is a statistical estimate from a computer vision model and is NOT a medical diagnosis."
            )
            
        messages = [{"role": "system", "content": system_prompt}]
        
        # 3. Append last 10 turns of history to prevent token overflow
        for turn in history[-10:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
            
        # 4. Append current user message
        messages.append({"role": "user", "content": user_message})
        
        try:
            completion = self.client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2, # Lower temperature for stable, clinical style responses
                max_tokens=1024,
                stream=True # Enable token streaming
            )
            for chunk in completion:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except Exception as e:
            logger.error(f"Groq API streaming completion failure: {e}")
            raise e

    def generate_response(
        self, 
        user_message: str, 
        history: List[Dict[str, str]], 
        analysis_context: str = None,
        model_name: str = "llama3-70b-8192"
    ) -> str:
        # Fallback to fully accumulated response by consuming the stream generator
        return "".join(list(self.generate_response_stream(user_message, history, analysis_context, model_name)))
