"""離線 e2e 的啟動檔：替換外部服務後載入正式的 app.py"""

import json
import os
import sys
import tempfile
from pathlib import Path

# Chainlit 只會把這個檔案所在的目錄加入 sys.path。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src.rag
import src.sheets_logger
from tests.fakes import (
    SCHOLARSHIP,
    BrokenStream,
    ScriptedLLM,
    Search,
    build_index,
    create_fake_service,
    create_memory_qdrant_clients,
    use_data_dir,
    write_documents,
)

SCRIPT = {
    "獎學金有哪些？": Search("有一項測試用獎學金。", (SCHOLARSHIP,)),
    "說個故事": Search("這是一個測試故事。"),
    "哈囉": "你好呀！",
    "壞掉": RuntimeError("llm failed"),
    "講到一半": BrokenStream("這是前半段"),
}


def create_offline_service():
    data_dir = Path(tempfile.mkdtemp(prefix="isrc-e2e-"))
    write_documents(data_dir)
    use_data_dir(data_dir)
    return create_fake_service(build_index(*create_memory_qdrant_clients()), ScriptedLLM(SCRIPT))


def record_log(**entry) -> None:
    with open(os.environ["E2E_LOG_PATH"], "a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


src.rag.create_rag_service = create_offline_service
src.sheets_logger.log_to_sheet = record_log

import app  # noqa: E402, F401
