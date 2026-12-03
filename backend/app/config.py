from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    mongo_url: str
    redis_url: str
    qdrant_url: str
    grobid_url: str
    celery_broker_url: str
    celery_result_backend: str
    jwt_secret: str
    mongo_database: str = "claimgraph"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    openalex_api_key: str = ""
    semantic_scholar_api_key: str = ""
    llm_base_url: str
    llm_model: str
    semantic_scholar_url: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    openalex_url: str = "https://api.openalex.org/works"
    arxiv_url: str = "https://export.arxiv.org/api/query"
    crossref_url: str = "https://api.crossref.org/works"
    fetch_timeout_seconds: float = 20
    semantic_scholar_interval_seconds: float = 1
    embedding_model: str = "allenai/specter2_base"
    embedding_adapter: str = "allenai/specter2"
    embedding_batch_size: int = 8
