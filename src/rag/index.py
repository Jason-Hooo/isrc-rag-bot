"""連線 Qdrant 並載入或建立向量索引"""

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TransformComponent
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.models import PayloadSchemaType

from src.rag.config import CATEGORY_FIELD, COLLECTION, DATA_DIR, TOPIC_FIELD, RAGConfig
from src.rag.metadata import build_file_metadata


def create_qdrant_clients(config: RAGConfig) -> tuple[QdrantClient, AsyncQdrantClient]:
    """建立 Qdrant Cloud 連線用的同步與非同步 clients。"""
    client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
    aclient = AsyncQdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
    return client, aclient


def _collection_size(client: QdrantClient) -> int:
    """取得 collection 的資料筆數，不存在時回傳 0。"""
    exists = client.collection_exists(collection_name=COLLECTION)
    size = client.count(collection_name=COLLECTION, exact=True).count if exists else 0
    print(f"[INFO] Collection exists: {exists}, size: {size}")
    return size


def _create_payload_indexes(client: QdrantClient) -> None:
    """為 metadata 欄位建立 payload index，失敗時只警告。"""
    try:
        print("[INFO] 正在為 Metadata 建立 Payload Index...")
        for field_name in (TOPIC_FIELD, CATEGORY_FIELD):
            client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        print("[INFO] Payload Index 建立完成！")
    except Exception as e:
        print(f"[WARNING] 建立 Payload Index 時發生狀況: {e}")


def _ingest_documents(
    client: QdrantClient,
    vector_store: QdrantVectorStore,
    embed_model: BaseEmbedding,
    splitter: TransformComponent,
) -> VectorStoreIndex:
    """讀取本機知識文件並寫入新的向量索引。"""
    try:
        documents = SimpleDirectoryReader(
            input_dir=str(DATA_DIR),
            recursive=True,
            required_exts=[".txt", ".pdf", ".docx"],
            file_metadata=build_file_metadata,
        ).load_data()
        print(f"[INFO] 載入 {len(documents)} 個文件")
    except Exception as e:
        print(f"[ERROR] 載入文件失敗: {e}")
        raise

    try:
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=StorageContext.from_defaults(vector_store=vector_store),
            embed_model=embed_model,
            transformations=[splitter],
            show_progress=True,
        )
    except Exception as e:
        print(f"[ERROR] 建立向量索引失敗: {e}")
        raise

    _create_payload_indexes(client)
    return index


def load_or_build_index(
    client: QdrantClient,
    aclient: AsyncQdrantClient,
    embed_model: BaseEmbedding,
    splitter: TransformComponent,
) -> VectorStoreIndex:
    """載入既有的向量索引；collection 為空時先匯入文件。"""
    try:
        vector_store = QdrantVectorStore(
            client=client,
            aclient=aclient,
            collection_name=COLLECTION,
        )
    except Exception as e:
        print(f"[ERROR] 建立 Qdrant 連線失敗: {e}")
        raise

    try:
        collection_size = _collection_size(client)
    except Exception as e:
        print(f"[ERROR] 檢查 collection 狀態失敗: {e}")
        raise

    if collection_size == 0:
        return _ingest_documents(client, vector_store, embed_model, splitter)

    try:
        return VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=embed_model,
            transformations=[splitter],
        )
    except Exception as e:
        print(f"[ERROR] 從向量存儲加載索引失敗: {e}")
        raise
