"""檢索工具的類別過濾、fallback 與狀態通知"""

from types import SimpleNamespace
from unittest.mock import sentinel

import pytest
from llama_index.core.vector_stores import FilterOperator

from src.rag.config import TOP_K
from src.rag.retrieval import build_filters, build_knowledge_tool
from src.rag.topics import ISSUES, RESOURCES

FIRST, SECOND = RESOURCES.categories[:2]
FOUND = "成功找到相關資料！正在整理回覆..."
RETRY = "在指定類別未找到足夠資訊，進行重新搜尋..."
FOUND_AFTER_RETRY = "已成功找到相關資料！重新整理回覆中..."
FAILED = "檢索過程發生錯誤，請稍後再試..."


def filter_tuples(filters):
    return [(f.key, f.value, f.operator) for f in filters.filters]


TOPIC_FILTER = ("topic", "resources", FilterOperator.EQ)


class FakeIndex:
    """記錄查詢時使用的類別，並依類別決定是否有來源"""

    def __init__(self, empty_for=(), error: Exception | None = None):
        self.empty_for = empty_for
        self.error = error
        self.engine_kwargs = []
        self.searches = []

    def as_query_engine(self, **kwargs):
        self.engine_kwargs.append(kwargs)
        category_filter = [f.value for f in kwargs["filters"].filters if f.key == "category"]
        categories = category_filter[0] if category_filter else None

        async def aquery(query):
            self.searches.append((query, categories))
            if self.error:
                raise self.error
            nodes = [] if categories in self.empty_for else ["node"]
            return SimpleNamespace(source_nodes=nodes, categories=categories)

        return SimpleNamespace(aquery=aquery)


@pytest.fixture
def statuses():
    return []


@pytest.fixture
def make_tool(statuses):
    async def record(message):
        statuses.append(message)

    def make(index, topic=RESOURCES, callback=record):
        return build_knowledge_tool(index, sentinel.llm, sentinel.reranker, topic, callback)

    return make


def test_filters_without_categories():
    assert filter_tuples(build_filters(RESOURCES)) == [TOPIC_FILTER]
    assert filter_tuples(build_filters(RESOURCES, [])) == [TOPIC_FILTER]


def test_filters_with_categories():
    assert filter_tuples(build_filters(RESOURCES, [FIRST, SECOND])) == [
        TOPIC_FILTER,
        ("category", [FIRST, SECOND], FilterOperator.IN),
    ]


def test_query_engine_receives_injected_models(make_tool):
    index = FakeIndex()
    make_tool(index)

    assert index.engine_kwargs[0]["llm"] is sentinel.llm
    assert index.engine_kwargs[0]["node_postprocessors"] == [sentinel.reranker]
    assert index.engine_kwargs[0]["similarity_top_k"] == TOP_K


def test_tool_metadata(make_tool):
    metadata = make_tool(FakeIndex()).metadata

    assert metadata.name == "isrc_knowledge_base"
    assert metadata.description == RESOURCES.tool_description
    assert set(metadata.get_parameters_dict()["properties"]) == {"query", "categories"}


@pytest.mark.parametrize("kwargs", [{}, {"categories": []}, {"categories": ["不存在的類別"]}])
async def test_no_valid_category_searches_whole_topic(make_tool, statuses, kwargs):
    index = FakeIndex()

    await make_tool(index).acall(query="問題", **kwargs)

    assert index.searches == [("問題", None)]
    assert statuses == [RESOURCES.search_status, FOUND]


async def test_issues_ignores_categories(make_tool, statuses):
    index = FakeIndex()

    await make_tool(index, ISSUES).acall(query="問題", categories=[FIRST])

    assert index.searches == [("問題", None)]
    assert statuses == [ISSUES.search_status, FOUND]


async def test_only_valid_categories_are_searched(make_tool, statuses):
    index = FakeIndex()

    output = await make_tool(index).acall(query="問題", categories=[FIRST, "不存在的類別", SECOND])

    assert index.searches == [("問題", [FIRST, SECOND])]
    assert output.raw_output.categories == [FIRST, SECOND]
    assert statuses == [f"正在搜尋相關資訊類別：{FIRST}, {SECOND}...", FOUND]


async def test_empty_category_falls_back_to_whole_topic(make_tool, statuses):
    index = FakeIndex(empty_for=([FIRST],))

    output = await make_tool(index).acall(query="問題", categories=[FIRST])

    assert index.searches == [("問題", [FIRST]), ("問題", None)]
    assert output.raw_output.categories is None
    assert output.raw_output.source_nodes == ["node"]
    assert statuses == [f"正在搜尋相關資訊類別：{FIRST}...", RETRY, FOUND_AFTER_RETRY]


async def test_no_result_does_not_report_found(make_tool, statuses):
    await make_tool(FakeIndex(empty_for=(None,))).acall(query="問題")

    assert statuses == [RESOURCES.search_status]


async def test_error_is_reported_and_raised(make_tool, statuses):
    tool = make_tool(FakeIndex(error=RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        await tool.acall(query="問題")
    assert statuses == [RESOURCES.search_status, FAILED]


async def test_callback_is_optional(make_tool):
    index = FakeIndex(empty_for=([FIRST],))

    await make_tool(index, callback=None).acall(query="問題", categories=[FIRST])

    assert len(index.searches) == 2
