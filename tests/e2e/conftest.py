"""e2e test 共用設定：以子行程啟動 Chainlit"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from dotenv import dotenv_values

from tests.live_checks import LiveCheckError, prepare_live_env

ROOT = Path(__file__).resolve().parents[2]
STARTUP_TIMEOUT = 90

# load_dotenv() 不會覆寫已存在的變數，填入假值後子行程就拿不到 .env 的真實憑證。
FAKE_ENV = {
    "GOOGLE_APPLICATION_CREDENTIALS": "/nonexistent/credentials.json",
    "GOOGLE_CLOUD_PROJECT": "fake-project",
    "GOOGLE_CLOUD_LOCATION": "fake-location",
    "GOOGLE_SHEET_NAME": "fake-sheet",
    "GOOGLE_WORKSHEET_NAME": "fake-worksheet",
    "JINAAI_API_KEY": "fake-key",
    "QDRANT_URL": "http://127.0.0.1:9",
    "QDRANT_API_KEY": "fake-key",
}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _is_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


@contextmanager
def run_chainlit(target: Path, env: Mapping[str, str], output: Path) -> Iterator[str]:
    """啟動 Chainlit 並回傳網址，結束時只關閉自己啟動的行程。"""
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "chainlit", "run", str(target), "--headless", "--host", "127.0.0.1", "--port", str(port)]
    with output.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.monotonic() + STARTUP_TIMEOUT
            while not _is_ready(url):
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(f"Chainlit 沒有成功啟動：\n{output.read_text(encoding='utf-8')}", pytrace=False)
                time.sleep(0.2)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    return {**browser_context_args, "locale": "zh-TW"}


@pytest.fixture(scope="session")
def offline_log(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("offline") / "conversations.jsonl"
    path.touch()
    return path


@pytest.fixture(scope="session")
def offline_url(offline_log) -> Iterator[str]:
    env = {**FAKE_ENV, "E2E_LOG_PATH": str(offline_log)}
    with run_chainlit(ROOT / "tests/e2e/fake_app.py", env, offline_log.with_name("server.log")) as url:
        yield url


@pytest.fixture
def new_logs(offline_log):
    """回傳讀取函式，只包含這個測試開始後新增的對話紀錄。"""

    def read() -> list[dict]:
        return [json.loads(line) for line in offline_log.read_text(encoding="utf-8").splitlines()]

    start = len(read())
    return lambda: read()[start:]


@pytest.fixture(scope="session")
def live_app(live_enabled, tmp_path_factory) -> Iterator[SimpleNamespace]:
    """通過安全檢查後，以真實服務啟動正式的 app.py。"""
    env = {name: value for name, value in dotenv_values(ROOT / ".env").items() if value}
    try:
        child_env, worksheet = prepare_live_env({**env, **os.environ})
    except LiveCheckError as e:
        pytest.fail(f"未啟動 app：{e}", pytrace=False)

    output = tmp_path_factory.mktemp("live") / "server.log"
    with run_chainlit(ROOT / "app.py", child_env, output) as url:
        yield SimpleNamespace(url=url, worksheet=worksheet)
