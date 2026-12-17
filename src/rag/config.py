"""RAG 的模型、檢索參數與環境變數設定"""

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

EMBED_MODEL = "jina-embeddings-v3"
LLM_MODEL = "gemini-2.5-flash"
COLLECTION = "isrc_rag"
TOP_K = 20
RERANKER_MODEL = "jina-reranker-v2-base-multilingual"
RERANK_TOP_N = 5
CHUNK_SIZE = 450
CHUNK_OVERLAP = 60
TEMPERATURE = 0.35
JINA_EMBED_BATCH_SIZE = 4
JINA_NUM_WORKERS = 1
JINA_REQUESTS_PER_MINUTE = 80
JINA_TOKENS_PER_MINUTE = 80_000

TOPIC_FIELD = "topic"
CATEGORY_FIELD = "category"


def _require_env(name: str) -> str:
    """讀取必填的環境變數，缺少時丟出 RuntimeError。"""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"記得去 .env 填寫 {name}")
    return value


@dataclass(frozen=True)
class RAGConfig:
    """連線外部服務所需的設定"""

    jina_api_key: str = field(repr=False)
    google_cloud_project: str
    google_cloud_location: str
    qdrant_url: str
    qdrant_api_key: str = field(repr=False)

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """從環境變數建立設定。"""
        return cls(
            jina_api_key=_require_env("JINAAI_API_KEY"),
            google_cloud_project=_require_env("GOOGLE_CLOUD_PROJECT"),
            google_cloud_location=_require_env("GOOGLE_CLOUD_LOCATION"),
            qdrant_url=_require_env("QDRANT_URL"),
            qdrant_api_key=_require_env("QDRANT_API_KEY"),
        )
