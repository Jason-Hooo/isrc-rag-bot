"""所有測試共用的 pytest 選項"""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--live",
        action="store_true",
        help="執行連線真實服務的 e2e smoke test（會產生 API 費用並寫入測試用工作表）",
    )


@pytest.fixture(scope="session")
def live_enabled(request) -> None:
    """沒有加上 --live 時略過測試。"""
    if not request.config.getoption("--live"):
        pytest.skip("需要加上 --live 才會執行")
