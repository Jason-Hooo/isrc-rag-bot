"""unit test 共用設定"""

import pytest

from tests.fakes import block_network


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    block_network(monkeypatch.setattr)
