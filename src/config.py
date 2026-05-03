from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://memory:memory@localhost:5432/memory"
    openai_api_key: str | None = None
    memory_auth_token: str | None = None
    port: int = 8080
    disable_reranker: bool = False

    @field_validator("disable_reranker", mode="before")
    @classmethod
    def _bool_from_env(cls, v: object) -> bool:
        if v is None or v == "":
            return False
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        return s in ("1", "true", "yes", "on")

    extraction_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    #: If > 0, /recall omits the stable-facts block when query↔memory cosine is below this (noise resistance).
    #: Set to 0 to always include stable facts (previous behaviour).
    recall_stable_min_cos: float = 0.2

    #: If > 0, /recall and /search drop hybrid hits when max cosine(query, any hit) is below this.
    #: Set to 0 to always return ranked results (previous behaviour).
    recall_ranked_min_cos: float = 0.2


def load_settings() -> Settings:
    return Settings()


settings = load_settings()
