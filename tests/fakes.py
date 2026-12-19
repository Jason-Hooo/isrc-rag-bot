"""各層測試共用的假服務：封鎖網路、假模型、記憶體版 Qdrant 與測試文件"""

import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from llama_index.core import MockEmbedding, VectorStoreIndex
from llama_index.core.base.llms.types import ToolCallBlock
from llama_index.core.llms import ChatMessage, ChatResponse
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.postprocessor import SimilarityPostprocessor
from pydantic import PrivateAttr
from qdrant_client import AsyncQdrantClient, QdrantClient

from src.rag import index as index_module
from src.rag import metadata as metadata_module
from src.rag.models import create_splitter
from src.rag.service import RAGServiceFactory
from src.rag.topics import ISSUES, RESOURCES

SetAttr = Callable[[Any, str, Any], None]

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

CULTURE, ADMISSION, SCHOLARSHIP, SUPPORT, CAREER = RESOURCES.categories
SCHOLARSHIP_TEXT = "測試用獎學金每學期受理申請。"
CULTURE_TEXT = "測試用文化活動在週五舉行。"
ISSUES_TEXT = "測試用部落小故事。"


class NetworkBlockedError(RuntimeError):
    """測試嘗試連線外部服務"""


def block_network(set_attr: SetAttr) -> None:
    """封鎖本機以外的連線，讓漏掉的外部呼叫立刻失敗。"""
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOCAL_HOSTS:
            raise NetworkBlockedError(f"測試不可連線外部服務: {address}")
        return real_connect(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if host is not None and host not in _LOCAL_HOSTS:
            raise NetworkBlockedError(f"測試不可連線外部服務: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    set_attr(socket.socket, "connect", connect)
    set_attr(socket, "getaddrinfo", getaddrinfo)


@dataclass(frozen=True)
class Search:
    """假 LLM 的回應：先呼叫知識庫工具，再回傳 answer"""

    answer: str
    categories: tuple[str, ...] = ()


@dataclass(frozen=True)
class BrokenStream:
    """假 LLM 的回應：串流完 text 後中斷"""

    text: str


class ScriptedLLM(MockFunctionCallingLLM):
    """依使用者問題照腳本回應，並記錄每次收到的訊息"""

    _script: dict[str, str | Search | BrokenStream | Exception] = PrivateAttr()
    _calls: list[list[ChatMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, script: dict[str, str | Search | BrokenStream | Exception]):
        super().__init__()
        self._script = script

    @property
    def calls(self) -> list[list[ChatMessage]]:
        return self._calls

    def _reply(self, messages: Sequence[ChatMessage]) -> ChatMessage:
        question = next(m.content for m in reversed(messages) if m.role == "user")
        reply = self._script[question]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, BrokenStream):
            return ChatMessage(role="assistant", content=reply.text, additional_kwargs={"broken": True})
        if isinstance(reply, str):
            return ChatMessage(role="assistant", content=reply)
        if messages[-1].role == "tool":
            return ChatMessage(role="assistant", content=reply.answer)
        kwargs: dict[str, Any] = {"query": question}
        if reply.categories:
            kwargs["categories"] = list(reply.categories)
        call = ToolCallBlock(tool_call_id="call-1", tool_name="isrc_knowledge_base", tool_kwargs=kwargs)
        return ChatMessage(role="assistant", blocks=[call])

    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any):
        self._calls.append(list(messages))
        message = self._reply(messages)

        async def stream():
            text = message.content or ""
            if not text:
                yield ChatResponse(message=message, delta="")
            for end in range(1, len(text) + 1):
                partial = ChatMessage(role="assistant", content=text[:end])
                yield ChatResponse(message=partial, delta=text[end - 1])
            if message.additional_kwargs.get("broken"):
                raise RuntimeError("stream failed")

        return stream()


def create_fake_embed_model() -> MockEmbedding:
    """所有文字的向量都相同，因此只能斷言找到哪些文件，不能斷言排序。"""
    return MockEmbedding(embed_dim=8)


def create_fake_reranker() -> SimilarityPostprocessor:
    """保留所有檢索結果的 reranker。"""
    return SimilarityPostprocessor(similarity_cutoff=0.0)


def create_memory_qdrant_clients() -> tuple[QdrantClient, AsyncQdrantClient]:
    """建立資料互通的記憶體版 Qdrant clients。"""
    client = QdrantClient(":memory:")
    aclient = AsyncQdrantClient(":memory:")
    # 記憶體版的同步與非同步 client 預設各存各的，共用內部 collections 才查得到同一份資料。
    aclient._client.collections = client._client.collections
    return client, aclient


def write_documents(data_dir: Path) -> None:
    """寫入兩個主題的測試文件，包含 .txt 與 .docx。"""
    scholarship = data_dir / RESOURCES.directory / SCHOLARSHIP / "scholarship.txt"
    culture = data_dir / RESOURCES.directory / CULTURE / "culture.docx"
    issues = data_dir / ISSUES.directory / "story.txt"
    for path in (scholarship, culture, issues):
        path.parent.mkdir(parents=True, exist_ok=True)

    scholarship.write_text(SCHOLARSHIP_TEXT, encoding="utf-8")
    issues.write_text(ISSUES_TEXT, encoding="utf-8")
    document = DocxDocument()
    document.add_paragraph(CULTURE_TEXT)
    document.save(str(culture))


def use_data_dir(data_dir: Path, set_attr: SetAttr = setattr) -> None:
    """讓匯入流程改讀測試文件；兩個模組各自 import 了 DATA_DIR。"""
    set_attr(index_module, "DATA_DIR", data_dir)
    set_attr(metadata_module, "DATA_DIR", data_dir)


def build_index(client: QdrantClient, aclient: AsyncQdrantClient) -> VectorStoreIndex:
    """以正式的匯入流程與假 embedding 載入或建立索引。"""
    return index_module.load_or_build_index(client, aclient, create_fake_embed_model(), create_splitter())


def create_fake_service(index: VectorStoreIndex, llm: ScriptedLLM) -> RAGServiceFactory:
    """以假模型組裝正式的 RAG 服務。"""
    return RAGServiceFactory(index=index, llm=llm, reranker_factory=create_fake_reranker)
