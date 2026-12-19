# Proposal

## Why

專案目前沒有任何自動化測試，檢索過濾、類別 fallback 與多輪記憶只能靠暫存腳本或連線真實服務手動確認，改壞了也不會有人知道。`src/rag/` 剛拆成可注入依賴的模組，現在可以不連外部服務就測到大部分行為。

## What Changes

- 新增 `tests/unit/`：逐一測試設定、主題、metadata、filter、檢索工具與 Sheets logger，不連線外部服務。
- 新增 `tests/integration/`：以假模型與記憶體版 Qdrant，測試文件匯入、檢索、Agent 工具呼叫與多輪對話的串接。
- 新增 `tests/e2e/`，以 Playwright 操作真正的 Chainlit 頁面，分成兩種：
  - 離線版：外部服務全部換成假的，免費且結果穩定。
  - 真實服務版（live）：少量 smoke test，連線 Gemini、Jina、Qdrant，並寫入同一份 Google Sheet 的測試用工作表；必須明確加上 `--live` 才會執行。
- 新增開發用依賴 `pytest`、`pytest-asyncio`、`pytest-playwright`，以及 pytest 設定。
- 對話紀錄的工作表名稱改由新的必填環境變數 `GOOGLE_WORKSHEET_NAME` 決定，不再寫死「第六版 RAG」。
- 修復測試發現的 bug：LLM 失敗時例外被吞掉，使用者只看到「未產生任何回覆。」，且會被寫入對話紀錄。改為顯示錯誤訊息，不寫入紀錄。
- 更新 `CLAUDE.md`、`README.md` 的測試說明，並在 `.dockerignore` 排除 `tests/`。

不在範圍內：除上述兩項外，修改 `app.py` 或 `src/` 的程式碼、建立 CI、設定覆蓋率門檻、評估 LLM 回答品質。測試若發現其他既有 bug，先回報，經使用者同意才修正。

## Capabilities

### New Capabilities

無。

### Modified Capabilities

無。新增測試與開發工具，並將工作表名稱移到設定；唯一影響聊天使用者的是修正錯誤情境，專案目前也沒有相關 spec，因此 `.openspec.yaml` 設定 `skip_specs: true`。

## Impact

- **程式碼**：新增 `tests/`；`src/sheets_logger.py` 改讀環境變數，`src/rag/service.py` 與 `app.py` 修正錯誤處理，其餘程式碼不變。
- **部署**：更新前須在執行環境設定 `GOOGLE_WORKSHEET_NAME=第六版 RAG`，否則 app 會照常回答，但不再寫入對話紀錄。
- **依賴**：只增加 dev group。正式映像檔以 `uv sync --no-dev` 建置，不受影響。執行 e2e 需另外安裝 Chromium。
- **費用與資料**：預設指令不產生費用。live 測試會呼叫付費 API、讀取 `.env` 指向的 Qdrant collection，並寫入測試用工作表。
