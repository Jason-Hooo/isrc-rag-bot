"""依知識文件的路徑產生 metadata"""

from pathlib import Path

from src.rag.config import CATEGORY_FIELD, DATA_DIR, TOPIC_FIELD
from src.rag.topics import TOPICS


def build_file_metadata(file_path: str) -> dict:
    """依 data/<主題>/<類別>/ 的目錄結構建立檔案層級的 metadata。"""
    try:
        parts = Path(file_path).resolve().relative_to(DATA_DIR.resolve()).parts
    except ValueError:
        parts = ()

    topic = next((t for t in TOPICS if parts and t.directory == parts[0]), None)
    if topic is None:
        raise ValueError("topic is None.")
    metadata = {"source_path": file_path, TOPIC_FIELD: topic.key}

    if topic.categories:
        if len(parts) < 2 or parts[1] not in topic.categories:
            raise ValueError("category is None.")
        metadata[CATEGORY_FIELD] = parts[1]
    return metadata
