"""
Central configuration module.
All settings are read from environment variables (populated from .env by
load_dotenv in each entry point). Import this module anywhere you need a
setting — never hardcode values in other files.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- OpenAI ---
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "1536"))
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # --- Qdrant ---
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "support_kb")

    # --- Retrieval ---
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    ALPHA: float = float(os.getenv("ALPHA", "0.6"))

    # --- Paths ---
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    KB_PATH: str = os.path.join(BASE_DIR, "data", "knowledge_base.csv")

    # --- API ---
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    def validate(self) -> None:
        """Raise early with a clear message if a required setting is missing."""
        if not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. "
                "Add it to your .env file or export it in your shell."
            )


settings = Settings()
