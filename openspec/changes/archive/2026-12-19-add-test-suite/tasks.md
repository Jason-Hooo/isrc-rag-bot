# Tasks

除第 5 組的 live 測試外，所有測試都不得連線外部服務。測試若發現 `app.py` 或 `src/` 的既有 bug，先回報使用者，不在此修改。

## 1. 測試環境

- [x] 1.1 以 `uv add --dev` 加入固定版本的 `pytest`、`pytest-asyncio`、`pytest-playwright`，並在 `pyproject.toml` 設定 `testpaths`（unit、integration）、`pythonpath`、`asyncio_mode` 與 importlib 匯入模式；以 `uv lock --check` 與 `uv run pytest --version` 成功，且既有依賴版本在 `uv.lock` 中未變動驗證
- [x] 1.2 建立 `tests/fakes.py`，提供封鎖對外網路的函式，並在 `tests/unit/conftest.py` 啟用；以一個測試確認連線外部位址會失敗驗證
- [x] 1.3 在 `.dockerignore` 加入 `tests/`；檢查規則涵蓋整個目錄以驗證

## 2. Unit tests

- [x] 2.1 撰寫 `test_config.py` 與 `test_topics.py`：每個必填變數缺漏時的錯誤、`repr` 不含 API key、主題查找、未知主題的 `ValueError`、兩個主題的 prompt 不同且都包含共用人設、工具描述列出所有類別；以測試通過驗證
- [x] 2.2 撰寫 `test_metadata.py`：五個類別、原民議題、未知主題、未知或缺少類別、`data/` 以外的路徑；以測試通過驗證
- [x] 2.3 撰寫 `test_models.py` 與 `test_index.py`：模型建構參數、空 collection 會匯入並建立兩個 payload index、非空 collection 直接載入、payload index 失敗只警告、其他失敗會往外丟；以測試通過驗證
- [x] 2.4 撰寫 `test_retrieval.py`：有無類別的 filter、無效類別改走全域搜尋、混合類別只留有效項目、類別無結果時 fallback、例外會通知並往外丟、沒有 callback 也能執行，並確認狀態訊息順序；以測試通過驗證
- [x] 2.5 撰寫 `test_sheets_logger.py`：缺少設定時不連線、金鑰檔存在與不存在時的憑證來源、寫入欄位順序與台北時區、多個來源的合併格式、寫入失敗不會往外丟；以測試通過驗證

## 3. Integration tests

- [x] 3.1 在 `fakes.py` 加入可設定腳本並記錄輸入的假 LLM、假 embedding、假 reranker、資料互通的記憶體版 Qdrant clients，以及產生兩個主題測試文件的函式，並建立 `tests/integration/conftest.py`；以 3.2 使用這些元件通過驗證
- [x] 3.2 撰寫 `test_ingestion_retrieval.py`：匯入 `.txt` 與 `.docx`、主題間不互相混入、單一與多個類別過濾、空類別 fallback、第二次載入不重複匯入，以及全域 `Settings` 未被初始化；以測試通過驗證
- [x] 3.3 撰寫 `test_chat_session.py`：工具呼叫後串流答案並收集來源、寒暄不檢索、第二輪帶入前文、`reset()` 清空記憶、不同 session 的記憶獨立；LLM 例外會往外丟；以測試通過驗證
- [x] 3.4 在 `README.md` 與 `CLAUDE.md` 加入 unit 與 integration 的目錄、分層原則與執行指令，保留 `README.md` 既有的未提交修改；以暫時移除 `.env` 相關環境變數後執行文件中的指令通過驗證

## 4. E2E：離線

- [x] 4.1 建立 `fake_app.py` 與 `tests/e2e/conftest.py`：子行程填入假憑證、使用空閒 port、等待頁面就緒、失敗時附上輸出、結束後關閉自己啟動的行程；以頁面可開啟、測試後沒有殘留行程驗證
- [x] 4.2 安裝 Chromium（下載前先告知使用者），撰寫 `test_chat_flow.py` 的主要流程：歡迎訊息與兩個主題按鈕、選擇主題後按鈕消失、提問後顯示答案與資訊來源、來源可點開看到原文、追問正常；以測試通過驗證
- [x] 4.3 補上其他情境：未選主題就提問會收到提示、寒暄不顯示資訊來源、服務出錯時動畫停止、對話紀錄的輪次與內容正確；以測試通過驗證
- [x] 4.4 在 `README.md` 與 `CLAUDE.md` 加入 Chromium 安裝與離線 e2e 指令；以依照文件指令執行成功驗證

## 5. E2E：真實服務

- [x] 5.1 在 `tests/conftest.py` 加入 `--live` 選項與 design.md 決策 5 的四項檢查；以未加選項時顯示 skip、模擬各項檢查不符時 app 不會啟動驗證
- [x] 5.2 撰寫 `test_live_smoke.py`：兩個主題各一問、其中一個追問一次，確認回覆非空、有資訊來源、測試用工作表新增對應紀錄；以未加 `--live` 時可被收集且全部 skip 驗證
- [x] 5.3 在 `.env.example`、`README.md` 與 `CLAUDE.md` 說明 `E2E_GOOGLE_WORKSHEET_NAME`、測試用工作表的建立方式、執行指令與費用提醒；以比對文件和實際檢查項目一致驗證
- [x] 5.4 取得使用者同意並確認測試用工作表已備妥後，執行一次 `uv run pytest tests/e2e --live`；以測試通過且正式工作表沒有新增測試紀錄驗證
- [x] 5.5 `src/sheets_logger.py` 的工作表名稱改讀必填環境變數 `GOOGLE_WORKSHEET_NAME`，live 測試以 `E2E_GOOGLE_WORKSHEET_NAME` 覆寫，並更新 `.env.example` 與 `README.md`；以 unit test 涵蓋缺漏與寫入指定工作表，且程式碼中沒有寫死的工作表名稱驗證

## 6. 整合驗證

- [x] 6.1 執行語法檢查、`uv run pytest` 與 `uv run pytest tests/e2e`；以全部通過，且 `git diff` 顯示 `app.py` 與 `src/` 只有 5.5 與第 7 組的變更驗證
- [x] 6.2 暫時改壞類別 fallback、主題過濾與 `turn_index` 各一處，確認對應測試會失敗後還原；以每處都有測試失敗，且還原後 `git diff` 沒有 `app.py` 與 `src/` 的變更驗證

## 7. 修復測試發現的 bug

- [x] 7.1 `stream_chat()` 讀完事件後 await `handler`；以 LLM 例外會往外丟、且同一 session 之後仍可繼續對話並保留前文的測試通過驗證
- [x] 7.2 `app.py` 出錯時顯示錯誤訊息並保留已串流的內容；以 e2e 確認思考動畫消失、不寫入對話紀錄、可繼續提問驗證
