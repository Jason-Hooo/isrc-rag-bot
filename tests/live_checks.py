"""live 測試啟動 app 前的安全檢查"""

from collections.abc import Callable, Mapping
from pathlib import Path

import google.auth
import gspread
from google.oauth2.service_account import Credentials
from qdrant_client import QdrantClient

from src.rag.config import COLLECTION
from src.sheets_logger import _SCOPES

REQUIRED_ENV = (
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "GOOGLE_SHEET_NAME",
    "GOOGLE_WORKSHEET_NAME",
    "JINAAI_API_KEY",
    "QDRANT_URL",
    "QDRANT_API_KEY",
)


class LiveCheckError(RuntimeError):
    """環境不適合執行 live 測試"""


def open_worksheet(env: Mapping[str, str], worksheet_name: str) -> gspread.Worksheet:
    """以和 app 相同的憑證來源開啟測試用工作表。"""
    key_file = Path(env["GOOGLE_APPLICATION_CREDENTIALS"])
    if key_file.exists():
        credentials = Credentials.from_service_account_file(str(key_file), scopes=_SCOPES)
    else:
        credentials, _ = google.auth.default(scopes=_SCOPES)
    return gspread.authorize(credentials).open(env["GOOGLE_SHEET_NAME"]).worksheet(worksheet_name)


def count_points(env: Mapping[str, str]) -> int:
    """取得 app 會使用的 collection 筆數，不存在時回傳 0。"""
    client = QdrantClient(url=env["QDRANT_URL"], api_key=env["QDRANT_API_KEY"])
    try:
        if not client.collection_exists(COLLECTION):
            return 0
        return client.count(COLLECTION, exact=True).count
    finally:
        client.close()


def prepare_live_env(
    env: Mapping[str, str],
    open_worksheet: Callable[[Mapping[str, str], str], gspread.Worksheet] = open_worksheet,
    count_points: Callable[[Mapping[str, str]], int] = count_points,
) -> tuple[dict[str, str], gspread.Worksheet]:
    """檢查環境並回傳 app 的環境變數與測試用工作表，不符時丟出 LiveCheckError。"""
    missing = [name for name in REQUIRED_ENV if not env.get(name)]
    if missing:
        raise LiveCheckError(f".env 缺少 {', '.join(missing)}")

    worksheet_name = env.get("E2E_GOOGLE_WORKSHEET_NAME")
    if not worksheet_name:
        raise LiveCheckError("請設定測試用的 E2E_GOOGLE_WORKSHEET_NAME")
    if worksheet_name == env["GOOGLE_WORKSHEET_NAME"]:
        raise LiveCheckError("E2E_GOOGLE_WORKSHEET_NAME 不可和 GOOGLE_WORKSHEET_NAME 相同")

    try:
        worksheet = open_worksheet(env, worksheet_name)
    except Exception as e:
        raise LiveCheckError(f"無法開啟測試用的「{worksheet_name}」工作表: {type(e).__name__}") from e

    if count_points(env) == 0:
        raise LiveCheckError(f"collection {COLLECTION} 沒有資料，啟動 app 會觸發匯入")

    child_env = {name: env[name] for name in REQUIRED_ENV}
    child_env["GOOGLE_WORKSHEET_NAME"] = worksheet_name
    return child_env, worksheet
