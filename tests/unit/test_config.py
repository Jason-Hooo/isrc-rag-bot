"""環境變數設定"""

import pytest

from src.rag.config import BASE_DIR, DATA_DIR, RAGConfig

ENV = {
    "JINAAI_API_KEY": "jina-secret",
    "GOOGLE_CLOUD_PROJECT": "project",
    "GOOGLE_CLOUD_LOCATION": "location",
    "QDRANT_URL": "https://qdrant.invalid",
    "QDRANT_API_KEY": "qdrant-secret",
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)


def test_from_env_reads_every_setting():
    assert RAGConfig.from_env() == RAGConfig(
        jina_api_key="jina-secret",
        google_cloud_project="project",
        google_cloud_location="location",
        qdrant_url="https://qdrant.invalid",
        qdrant_api_key="qdrant-secret",
    )


@pytest.mark.parametrize("name", ENV)
@pytest.mark.parametrize("value", [None, ""])
def test_missing_variable_is_named_in_error(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)

    with pytest.raises(RuntimeError, match=name):
        RAGConfig.from_env()


def test_repr_hides_api_keys():
    text = repr(RAGConfig.from_env())

    assert "jina-secret" not in text
    assert "qdrant-secret" not in text


def test_data_dir_is_under_repository_root():
    assert (BASE_DIR / "app.py").is_file()
    assert DATA_DIR == BASE_DIR / "data"
