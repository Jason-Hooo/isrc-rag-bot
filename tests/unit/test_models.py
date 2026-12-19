"""模型建立函式傳給第三方套件的參數"""

from unittest.mock import Mock

import pytest

from src.rag import config as settings
from src.rag import models

CONFIG = settings.RAGConfig(
    jina_api_key="jina-key",
    google_cloud_project="project",
    google_cloud_location="location",
    qdrant_url="https://qdrant.invalid",
    qdrant_api_key="qdrant-key",
)


@pytest.fixture
def patch_model(monkeypatch):
    def patch(name: str) -> Mock:
        mock = Mock()
        monkeypatch.setattr(models, name, mock)
        return mock

    return patch


def test_splitter_uses_configured_chunk_size():
    splitter = models.create_splitter()

    assert splitter.chunk_size == settings.CHUNK_SIZE
    assert splitter.chunk_overlap == settings.CHUNK_OVERLAP


def test_embed_model_is_rate_limited(patch_model):
    embedding = patch_model("JinaEmbedding")
    limiter = patch_model("TokenBucketRateLimiter")

    assert models.create_embed_model(CONFIG) is embedding.return_value
    limiter.assert_called_once_with(
        requests_per_minute=settings.JINA_REQUESTS_PER_MINUTE,
        tokens_per_minute=settings.JINA_TOKENS_PER_MINUTE,
    )
    embedding.assert_called_once_with(
        api_key="jina-key",
        model=settings.EMBED_MODEL,
        task="retrieval.passage",
        embed_batch_size=settings.JINA_EMBED_BATCH_SIZE,
        num_workers=settings.JINA_NUM_WORKERS,
        rate_limiter=limiter.return_value,
    )


def test_llm_uses_vertex_ai(patch_model):
    llm = patch_model("GoogleGenAI")

    assert models.create_llm(CONFIG) is llm.return_value
    llm.assert_called_once_with(
        model=settings.LLM_MODEL,
        vertexai_config={"project": "project", "location": "location"},
        temperature=settings.TEMPERATURE,
        max_retries=10,
    )


def test_reranker_uses_configured_top_n(patch_model):
    reranker = patch_model("JinaRerank")

    assert models.create_reranker(CONFIG) is reranker.return_value
    reranker.assert_called_once_with(
        api_key="jina-key",
        model=settings.RERANKER_MODEL,
        top_n=settings.RERANK_TOP_N,
    )
