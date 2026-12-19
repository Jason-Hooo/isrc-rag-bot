"""integration test 共用設定"""

import pytest

from tests.fakes import (
    block_network,
    build_index,
    create_memory_qdrant_clients,
    use_data_dir,
    write_documents,
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    block_network(monkeypatch.setattr)


@pytest.fixture
def qdrant_clients(tmp_path, monkeypatch):
    """記憶體版 Qdrant，並將匯入來源指向測試文件。"""
    data_dir = tmp_path / "data"
    write_documents(data_dir)
    use_data_dir(data_dir, monkeypatch.setattr)
    return create_memory_qdrant_clients()


@pytest.fixture
def index(qdrant_clients):
    return build_index(*qdrant_clients)
