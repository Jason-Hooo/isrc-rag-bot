# Proposal

## Why

`src/rag.py` 在單一檔案（446 行）內同時負責環境變數、模型建立、Qdrant 連線、文件匯入、prompt、檢索策略與對話 session，且彼此透過全域 `Settings`、模組常數與 `if topic == ...` 分支互相牽連。結果是改一處要讀全檔、新增主題要改多個地方，而且 `MultiTurnRAGService` 的建構子會直接連線外部服務，檢索與 fallback 邏輯難以脫離外部服務單獨執行或檢查。

## What Changes

- 將 `src/rag.py` 改為 `src/rag/` package，依職責拆成設定、主題定義、metadata、模型建立、索引、檢索、對話 session 等模組。
- 外部依賴（LLM、embedding、reranker、index）改由單一組裝入口建立後注入，不再寫入 LlamaIndex 全域 `Settings`，建構 session 也不再觸發連線。
- 主題差異（資料夾、system prompt、工具描述、是否支援類別、狀態訊息）集中為主題定義，取代散落的條件分支。
- `app.py` 只調整 import 與 `base_service` 的建立方式；對話流程、UI 與 `new_session()`、`stream_chat()`、`status_callback` 的用法不變。
- 同步更新 `CLAUDE.md`、`README.md` 的結構說明與指令，以及 `.dockerignore` 的巢狀 `__pycache__` 規則。

不在範圍內：調整 prompt 內容、模型與檢索參數、Qdrant collection 或資料格式、`sheets_logger.py`、UI 文案，將 `print` 換成 logging，以及建立自動化測試。

## Capabilities

### New Capabilities

無。

### Modified Capabilities

無。這是純重構，使用者可觀察的行為不變，因此 `.openspec.yaml` 設定 `skip_specs: true`。

## Impact

- **程式碼**：`src/rag.py` 移除，由 `src/rag/` 取代；`app.py` 小幅修改。
- **內部 API**：`MultiTurnRAGService(topic="resources")` 不再自行建立索引，改用 `create_rag_service()`。repo 內唯一的呼叫者是 `app.py`。
- **依賴**：無變動。
- **資料與部署**：既有 Qdrant collection 可直接沿用，不需重新匯入；環境變數與啟動指令不變。
