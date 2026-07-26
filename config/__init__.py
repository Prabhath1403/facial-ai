"""
Application settings — loaded from .env via pydantic-settings.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    GEMINI_API_KEY: str = "your-gemini-api-key-here"
    GEMINI_MODEL: str = "gemini-3-flash-preview"

    MODEL_PATH: str = "best_model.pth"
    CONFIDENCE_THRESHOLD: float = 0.6
    HF_MODEL_REPO: str = "Prabhath18/Skincare-ai"
    HF_MODEL_FILENAME: str = "best_model.pth"
    HF_TOKEN: str = ""

    # System Design Rate Limiting
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 15
    RATE_LIMIT_WINDOW_SECONDS: int = 60

    # Supabase Integration
    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""
    SUPABASE_TABLE: str = "products"

    # The exactly ordered 22 classes the model was trained on
    MODEL_CLASSES: list[str] = [
        "Acne",
        "Actinic Keratosis",
        "Benign Tumors",
        "Bullous Diseases",
        "Candidiasis",
        "Drug Eruption",
        "Eczema",
        "Infestations & Bites",
        "Lichen",
        "Lupus",
        "Moles",
        "Psoriasis",
        "Rosacea",
        "Seborrheic Keratoses",
        "Skin Cancer",
        "Sun / Sunlight Damage",
        "Tinea (Fungal Infection)",
        "Unknown / Normal Skin",
        "Vascular Tumors",
        "Vasculitis",
        "Vitiligo",
        "Warts"
    ]

    # Class names that trigger the hard-coded escalation bypass
    ESCALATION_CLASSES: list[str] = ["Skin Cancer", "Actinic Keratosis"]

    HOST: str = "0.0.0.0"
    PORT: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
