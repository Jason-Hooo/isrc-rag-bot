"""建立 LLM、embedding、reranker 與文字切分器"""

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.rate_limiter import TokenBucketRateLimiter
from llama_index.embeddings.jinaai import JinaEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.postprocessor.jinaai_rerank import JinaRerank

from src.rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    JINA_EMBED_BATCH_SIZE,
    JINA_NUM_WORKERS,
    JINA_REQUESTS_PER_MINUTE,
    JINA_TOKENS_PER_MINUTE,
    LLM_MODEL,
    RERANK_TOP_N,
    RERANKER_MODEL,
    TEMPERATURE,
    RAGConfig,
)


def create_splitter() -> SentenceSplitter:
    """建立文件匯入用的文字切分器。"""
    return SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def create_embed_model(config: RAGConfig) -> JinaEmbedding:
    """建立有速率限制的 Jina embedding 模型。"""
    return JinaEmbedding(
        api_key=config.jina_api_key,
        model=EMBED_MODEL,
        task="retrieval.passage",
        embed_batch_size=JINA_EMBED_BATCH_SIZE,
        num_workers=JINA_NUM_WORKERS,
        rate_limiter=TokenBucketRateLimiter(
            requests_per_minute=JINA_REQUESTS_PER_MINUTE,
            tokens_per_minute=JINA_TOKENS_PER_MINUTE,
        ),
    )


def create_llm(config: RAGConfig) -> GoogleGenAI:
    """建立透過 Vertex AI 呼叫的 Gemini 模型。"""
    return GoogleGenAI(
        model=LLM_MODEL,
        vertexai_config={
            "project": config.google_cloud_project,
            "location": config.google_cloud_location,
        },
        temperature=TEMPERATURE,
        max_retries=10,
    )


def create_reranker(config: RAGConfig) -> JinaRerank:
    """建立 Jina reranker。"""
    return JinaRerank(
        api_key=config.jina_api_key,
        model=RERANKER_MODEL,
        top_n=RERANK_TOP_N,
    )
