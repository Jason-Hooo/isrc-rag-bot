"""支援多輪對話的 Agentic RAG 服務與其組裝入口"""

from collections.abc import Callable

from llama_index.core import VectorStoreIndex
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.agent.workflow.workflow_events import AgentStream, ToolCallResult
from llama_index.core.llms import LLM
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.workflow import Context

from src.rag.config import RAGConfig
from src.rag.index import create_qdrant_clients, load_or_build_index
from src.rag.models import create_embed_model, create_llm, create_reranker, create_splitter
from src.rag.retrieval import StatusCallback, build_knowledge_tool
from src.rag.topics import get_topic


class MultiTurnRAGService:
    """單一對話 session：持有主題專屬的 Agent 與獨立的對話記憶"""

    def __init__(
        self,
        topic: str,
        index: VectorStoreIndex,
        llm: LLM,
        reranker: BaseNodePostprocessor,
        ctx: Context | None = None,
    ):
        self.topic = topic
        self.status_callback: StatusCallback | None = None
        topic_definition = get_topic(topic)

        async def _tool_callback(msg: str):
            if self.status_callback:
                await self.status_callback(msg)

        knowledge_tool = build_knowledge_tool(
            index=index,
            llm=llm,
            reranker=reranker,
            topic=topic_definition,
            status_callback=_tool_callback,
        )

        self.agent = FunctionAgent(
            name="isrc_agent",
            description="政大原資中心智慧夥伴",
            system_prompt=topic_definition.system_prompt,
            tools=[knowledge_tool],
            llm=llm,
        )

        self.workflow = AgentWorkflow(agents=[self.agent], root_agent=self.agent.name)
        self.ctx = ctx or Context(workflow=self.workflow)

    def stream_chat(self, question: str):
        """stream chat: 回傳串流對話函數與參考資料片段"""
        meta: dict[str, list] = {"source_nodes": []}

        async def _stream():
            try:
                print(f"[INFO] 開始執行 workflow，問題: {question}")
                handler = self.workflow.run(user_msg=question, ctx=self.ctx)

                async for event in handler.stream_events():
                    if isinstance(event, AgentStream):
                        yield event.delta
                    elif isinstance(event, ToolCallResult):
                        raw = getattr(event.tool_output, "raw_output", None)
                        nodes = getattr(raw, "source_nodes", []) if raw else []
                        if nodes:
                            meta["source_nodes"].extend(nodes)
                            print(f"[INFO] 找到 {len(nodes)} 個參考來源")

                await handler # 事件串流在 workflow 失敗時也會正常結束，await 才會丟出例外。
                self.ctx = handler.ctx
                print("[INFO] workflow 執行完成")
            except Exception as e:
                print(f"[ERROR] stream_chat 執行失敗: {e}")
                raise

        return _stream(), meta

    def reset(self) -> None:
        """重置 Context 以清空對話記憶"""
        self.ctx = Context(workflow=self.workflow)


class RAGServiceFactory:
    """持有共用的索引與模型，為每個對話建立獨立的 session"""

    def __init__(
        self,
        index: VectorStoreIndex,
        llm: LLM,
        reranker_factory: Callable[[], BaseNodePostprocessor],
    ):
        self._index = index
        self._llm = llm
        self._reranker_factory = reranker_factory

    def new_session(self, topic: str) -> MultiTurnRAGService:
        """產生一個對話記憶獨立的新 session"""
        return MultiTurnRAGService(
            topic=topic,
            index=self._index,
            llm=self._llm,
            reranker=self._reranker_factory(),
        )


def create_rag_service() -> RAGServiceFactory:
    """讀取設定、連線外部服務，並組裝 RAG 服務。"""
    try:
        config = RAGConfig.from_env()
        splitter = create_splitter()
        embed_model = create_embed_model(config)
        llm = create_llm(config)
    except Exception as e:
        print(f"[ERROR] 初始化設定失敗: {e}")
        raise

    try:
        client, aclient = create_qdrant_clients(config)
    except Exception as e:
        print(f"[ERROR] 建立 Qdrant 連線失敗: {e}")
        raise

    index = load_or_build_index(client, aclient, embed_model, splitter)
    return RAGServiceFactory(
        index=index,
        llm=llm,
        reranker_factory=lambda: create_reranker(config),
    )
