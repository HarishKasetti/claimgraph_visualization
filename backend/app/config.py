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
    upload_root: Path = Path("uploads")
    upload_max_files: int = 20
    upload_max_bytes: int = 25 * 1024 * 1024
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
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    scifact_train_batch_size: int = 1
    scifact_train_max_length: int = 256
    scifact_train_epochs: int = 3
    scifact_vote_threshold_grid: list[float] = [0.5, 0.6, 0.7, 0.8, 0.9]
    scifact_vote_paper_grid: list[int] = [2, 3, 4]
    retrieval_limit: int = 40
    relevance_threshold: float = 0.0
    relevance_threshold_path: Path = Path("eval/cache/gate_tuning_threshold.json")
    min_claim_term_coverage: float = 0.8
    llm_timeout_seconds: float = 120
    min_relevant_chunks: int = 3
    min_verdict_stance_chunks: int = 2
    min_evidence_papers: int = 2
    stance_probability_threshold: float = 0.8
    min_plane_points: int = 5
    max_plane_components: int = 8
    ambiguity_margin: float = 0.25
    verdict_confidence_threshold: float = 0.65
    calibrator_path: str = "calibrator.joblib"
    max_retries: int = 2
