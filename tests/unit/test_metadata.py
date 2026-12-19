"""由文件路徑產生 metadata"""

import pytest

from src.rag import metadata
from src.rag.topics import RESOURCES


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    path = tmp_path / "data"
    monkeypatch.setattr(metadata, "DATA_DIR", path)
    return path


@pytest.mark.parametrize("category", RESOURCES.categories)
def test_resources_document_has_topic_and_category(data_dir, category):
    path = str(data_dir / "校園資源" / category / "nested" / "a.txt")

    assert metadata.build_file_metadata(path) == {
        "source_path": path,
        "topic": "resources",
        "category": category,
    }


def test_issues_document_has_topic_only(data_dir):
    path = str(data_dir / "原民議題" / "a.txt")

    assert metadata.build_file_metadata(path) == {"source_path": path, "topic": "issues"}


@pytest.mark.parametrize("relative", ["其他主題/a.txt", "a.txt", "../校園資源/a.txt"])
def test_unknown_topic_is_rejected(data_dir, relative):
    with pytest.raises(ValueError, match="topic"):
        metadata.build_file_metadata(str(data_dir / relative))


@pytest.mark.parametrize("relative", ["校園資源/其他類別/a.txt", "校園資源/a.txt"])
def test_unknown_category_is_rejected(data_dir, relative):
    with pytest.raises(ValueError, match="category"):
        metadata.build_file_metadata(str(data_dir / relative))
