from functools import cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    CHAT_MODEL_API_KEY: str
    CHAT_MODEL: str = "gemini-3.5-flash-lite"
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIMENSIONS: int = 768
    DATABASE_URL: str
    CHAT_MODEL_PROVIDER: str = "google_genai"
    MAX_DISTANCE: float = 0.4

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        case_sensitive=False,
        extra="ignore",
    )


@cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
