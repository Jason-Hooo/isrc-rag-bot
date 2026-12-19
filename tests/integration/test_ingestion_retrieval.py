"""從匯入文件到檢索工具的完整流程"""

import pytest
from llama_index.core import Settings

from src.rag.config import COLLECTION
from src.rag.retrieval import build_knowledge_tool
from src.rag.topics import ISSUES, RESOURCES
from tests.fakes import (
    CAREER,
    CULTURE,
    CULTURE_TEXT,
    ISSUES_TEXT,
    SCHOLARSHIP,
    SCHOLARSHIP_TEXT,
    ScriptedLLM,
    build_index,
    create_fake_reranker,
)


async def search(index, topic, categories=None) -> set[str]:
    tool = build_knowledge_tool(index, ScriptedLLM({}), create_fake_reranker(), topic)
    output = await tool.acall(query="問題", categories=categories)
    return {node.get_content() for node in output.raw_output.source_nodes}


@pytest.mark.parametrize(
    ("topic", "expected"),
    [(RESOURCES, {SCHOLARSHIP_TEXT, CULTURE_TEXT}), (ISSUES, {ISSUES_TEXT})],
    ids=["resources", "issues"],
)
async def test_search_stays_within_topic(index, topic, expected):
    assert await search(index, topic) == expected


async def test_single_category(index):
    assert await search(index, RESOURCES, [CULTURE]) == {CULTURE_TEXT}


async def test_multiple_categories(index):
    assert await search(index, RESOURCES, [CULTURE, SCHOLARSHIP, CAREER]) == {CULTURE_TEXT, SCHOLARSHIP_TEXT}


async def test_category_without_documents_falls_back(index):
    assert await search(index, RESOURCES, [CAREER]) == {SCHOLARSHIP_TEXT, CULTURE_TEXT}


async def test_second_load_reuses_collection(index, qdrant_clients):
    client, _ = qdrant_clients
    before = client.count(COLLECTION).count

    reloaded = build_index(*qdrant_clients)

    assert before == 3
    assert client.count(COLLECTION).count == before
    assert await search(reloaded, ISSUES) == {ISSUES_TEXT}


async def test_global_settings_stay_uninitialized(index):
    await search(index, RESOURCES, [CULTURE])

    assert Settings._llm is None
    assert Settings._embed_model is None
