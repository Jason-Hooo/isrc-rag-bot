"""知識庫檢索策略與供 Agent 呼叫的工具"""

from collections.abc import Awaitable, Callable

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.llms import LLM
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.tools import FunctionTool
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

from src.rag.config import CATEGORY_FIELD, TOP_K, TOPIC_FIELD
from src.rag.topics import Topic

StatusCallback = Callable[[str], Awaitable[None]]

_FOUND_STATUS = "成功找到相關資料！正在整理回覆..."


def build_filters(topic: Topic, categories: list[str] | None = None) -> MetadataFilters:
    """建立帶有 topic 與可選 category 的 MetadataFilters。"""
    filters = [MetadataFilter(key=TOPIC_FIELD, value=topic.key, operator=FilterOperator.EQ)]
    if categories:
        filters.append(MetadataFilter(key=CATEGORY_FIELD, value=categories, operator=FilterOperator.IN))
    return MetadataFilters(filters=filters)


def build_knowledge_tool(
    index: VectorStoreIndex,
    llm: LLM,
    reranker: BaseNodePostprocessor,
    topic: Topic,
    status_callback: StatusCallback | None = None,
) -> FunctionTool:
    """建立可由 Agent 呼叫的原資中心知識庫工具。"""

    def create_query_engine(categories: list[str] | None = None) -> BaseQueryEngine:
        return index.as_query_engine(
            llm=llm,
            similarity_top_k=TOP_K,
            node_postprocessors=[reranker],
            filters=build_filters(topic, categories),
        )

    async def notify(message: str) -> None:
        if status_callback:
            await status_callback(message)

    async def run_query(engine: BaseQueryEngine, query: str, found_status: str = _FOUND_STATUS):
        response = await engine.aquery(query)
        if getattr(response, "source_nodes", None):
            await notify(found_status)
        return response

    topic_query_engine = create_query_engine()

    async def search_isrc_knowledge(query: str, categories: list[str] = None):
        """查詢原資中心知識庫，必要時可用 categories 陣列限縮一個或多個檢索範圍。"""
        try:
            valid_categories = [c for c in categories or [] if c in topic.categories]

            if not valid_categories:
                if topic.categories:
                    print(f"{topic.directory}全域搜尋，無指定類別或類別不匹配，categories = {categories or []}")
                await notify(topic.search_status)
                return await run_query(topic_query_engine, query)

            category_query_engine = create_query_engine(valid_categories)
            await notify(f"正在搜尋相關資訊類別：{', '.join(valid_categories)}...")
            response = await run_query(category_query_engine, query)
            if getattr(response, "source_nodes", None):
                print(f"僅搜尋: {valid_categories} 類別，成功找到相關資訊")
                return response

            print(f"僅搜尋: {valid_categories} 類別，但沒有找到任何資訊，退回{topic.directory}全域搜尋")
            await notify("在指定類別未找到足夠資訊，進行重新搜尋...")
            return await run_query(
                topic_query_engine,
                query,
                found_status="已成功找到相關資料！重新整理回覆中...",
            )
        except Exception as e:
            print(f"[ERROR] 檢索知識庫失敗: {e}")
            await notify("檢索過程發生錯誤，請稍後再試...")
            raise

    return FunctionTool.from_defaults(
        async_fn=search_isrc_knowledge,
        name="isrc_knowledge_base",
        description=topic.tool_description,
    )
