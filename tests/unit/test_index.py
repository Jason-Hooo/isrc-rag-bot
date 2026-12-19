"""載入或建立索引的分支與錯誤處理"""

from unittest.mock import Mock, call, sentinel

import pytest
from qdrant_client.models import PayloadSchemaType

from src.rag import index
from src.rag.config import COLLECTION


@pytest.fixture
def mocks(monkeypatch):
    """以假物件取代 LlamaIndex 的讀取、向量庫與索引。"""
    names = ("QdrantVectorStore", "SimpleDirectoryReader", "StorageContext", "VectorStoreIndex")
    parent = Mock()
    for name in names:
        monkeypatch.setattr(index, name, getattr(parent, name))
    parent.SimpleDirectoryReader.return_value.load_data.return_value = [sentinel.document]
    return parent


def make_client(size: int | None) -> Mock:
    """size 為 None 代表 collection 不存在。"""
    client = Mock()
    client.collection_exists.return_value = size is not None
    client.count.return_value.count = size
    return client


def load(client: Mock):
    return index.load_or_build_index(client, sentinel.aclient, sentinel.embed_model, sentinel.splitter)


@pytest.mark.parametrize("size", [None, 0])
def test_empty_collection_ingests_documents(mocks, size):
    client = make_client(size)

    assert load(client) is mocks.VectorStoreIndex.from_documents.return_value

    reader_kwargs = mocks.SimpleDirectoryReader.call_args.kwargs
    assert reader_kwargs["input_dir"] == str(index.DATA_DIR)
    assert reader_kwargs["recursive"] is True
    assert reader_kwargs["required_exts"] == [".txt", ".pdf", ".docx"]
    assert reader_kwargs["file_metadata"] is index.build_file_metadata
    args, kwargs = mocks.VectorStoreIndex.from_documents.call_args
    assert args == ([sentinel.document],)
    assert kwargs["embed_model"] is sentinel.embed_model
    assert kwargs["transformations"] == [sentinel.splitter]
    assert client.create_payload_index.call_args_list == [
        call(collection_name=COLLECTION, field_name=name, field_schema=PayloadSchemaType.KEYWORD)
        for name in ("topic", "category")
    ]


def test_existing_collection_is_loaded_without_ingesting(mocks):
    client = make_client(3)

    assert load(client) is mocks.VectorStoreIndex.from_vector_store.return_value

    mocks.VectorStoreIndex.from_vector_store.assert_called_once_with(
        mocks.QdrantVectorStore.return_value,
        embed_model=sentinel.embed_model,
        transformations=[sentinel.splitter],
    )
    mocks.SimpleDirectoryReader.assert_not_called()
    mocks.VectorStoreIndex.from_documents.assert_not_called()
    client.create_payload_index.assert_not_called()


def test_payload_index_failure_only_warns(mocks, capsys):
    client = make_client(0)
    client.create_payload_index.side_effect = RuntimeError("index failed")

    assert load(client) is mocks.VectorStoreIndex.from_documents.return_value
    assert "[WARNING]" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("size", "target"),
    [
        (0, "QdrantVectorStore"),
        (0, "SimpleDirectoryReader"),
        (0, "VectorStoreIndex.from_documents"),
        (3, "VectorStoreIndex.from_vector_store"),
    ],
)
def test_other_failures_are_raised(mocks, size, target):
    mocks.configure_mock(**{f"{target}.side_effect": RuntimeError("boom")})

    with pytest.raises(RuntimeError, match="boom"):
        load(make_client(size))


def test_collection_check_failure_is_raised(mocks):
    client = make_client(0)
    client.collection_exists.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        load(client)
    mocks.VectorStoreIndex.from_documents.assert_not_called()


def test_clients_use_configured_endpoint(monkeypatch):
    sync_client, async_client = Mock(), Mock()
    monkeypatch.setattr(index, "QdrantClient", sync_client)
    monkeypatch.setattr(index, "AsyncQdrantClient", async_client)

    clients = index.create_qdrant_clients(Mock(qdrant_url="https://qdrant.invalid", qdrant_api_key="key"))

    assert clients == (sync_client.return_value, async_client.return_value)
    for client in (sync_client, async_client):
        client.assert_called_once_with(url="https://qdrant.invalid", api_key="key")
