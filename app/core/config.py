import os
import json
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List

class Settings(BaseSettings):
    GROQ_API_KEY: str = "gsk_your_actual_key_here"
    MODEL_PATH: str = "/home/prabhath/Documents/aura_dataset/best_model.pth"
    CLASS_NAMES_RAW: str = '["Acne and Rosacea Photos","Cellulitis Impetigo and other Bacterial Infections","Eczema Photos","Heathy","malignant","Psoriasis pictures","Lichen Planus and related diseases","Scabies Lyme Disease and other Infestations and Bites","Seborrheic Keratoses and other Benign Tumors","Tinea Ringworm Candidiasis and other Fungal Infections","Warts Molluscum and other Viral Infections"]'
    DATABASE_URL: str = "sqlite:///./skincare_chatbot.db"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    @property
    def CLASS_NAMES(self) -> List[str]:
        try:
            return json.loads(self.CLASS_NAMES_RAW)
        except Exception:
            # Fallback to splitting by comma if json parsing fails
            return [c.strip() for c in self.CLASS_NAMES_RAW.replace('[', '').replace(']', '').replace('"', '').split(',')]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
