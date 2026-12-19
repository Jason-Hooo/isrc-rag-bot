# Tasks

以下「暫存腳本」都放在 repo 外，不提交，也不連線外部服務。「重構前版本」指開始實作前 commit 中的 `src/rag.py`。

## 1. 建立 package 並抽出無外部依賴的模組

- [x] 1.1 將重構前的 `src/rag.py` 另存到 repo 外供比對，再以 `git mv` 移至 `src/rag/service.py`，新增 `__init__.py` 匯出並修正 `DATA_DIR` 層級；以 `from src.rag import MultiTurnRAGService` 成功，且 `DATA_DIR` 為 repo 根目錄的 `data/` 驗證
- [x] 1.2 抽出 `config.py`，包含常數與 `RAGConfig.from_env()`；以暫存腳本驗證常數值、每個缺漏變數的錯誤訊息與檢查順序和重構前相同，且 `repr` 不含 API key
- [x] 1.3 抽出 `topics.py`，以 `Topic` 定義兩個主題，未知主題丟出 `ValueError`；以暫存腳本驗證查找行為，並逐字比對組合後的 system prompt 與工具描述和重構前相同
- [x] 1.4 抽出 `metadata.py`，資料夾與類別對應改由 `topics.py` 提供；以暫存腳本比對兩個主題、五個類別、未知主題、未知類別與 `data/` 以外路徑的結果和重構前相同
- [x] 1.5 在 `.dockerignore` 加入 `**/__pycache__/` 與 `**/*.pyc`；檢查規則涵蓋 `src/rag/__pycache__/` 以驗證

## 2. 抽出外部依賴與檢索

- [x] 2.1 抽出 `models.py`，提供 LLM、embedding、reranker、splitter 的建立函式；以暫存腳本攔截建構參數，驗證和重構前相同
- [x] 2.2 抽出 `index.py`，將 embedding 與 splitter 改為參數傳入；以暫存腳本搭配假 client，驗證空 collection 會匯入並建立兩個 payload index、非空 collection 直接載入、payload index 失敗只警告
- [x] 2.3 抽出 `retrieval.py`，合併重複的查詢與通知流程並明確傳入 LLM；以暫存腳本搭配假 index，比對原民議題、無效類別、有效類別、fallback 與例外情境的 filter 和狀態訊息順序，以及工具名稱與參數 schema，皆和重構前相同
- [x] 2.4 以暫存腳本搭配 mock 模型與記憶體版 Qdrant，執行匯入到檢索的完整流程；驗證主題過濾正確，且 `Settings` 的 LLM 與 embedding 未被初始化

## 3. 組裝與切換

- [x] 3.1 將 `MultiTurnRAGService` 改為接收注入的依賴，新增 `RAGServiceFactory` 與 `create_rag_service()`；以暫存腳本驗證建立 session 不會連線、各 session 的 `Context` 與 reranker 獨立，且 `stream_chat()`、`reset()`、`status_callback` 行為不變
- [x] 3.2 更新 `app.py` 的 import 與 `base_service`，並移除 package 內的 `load_dotenv()` 與全域 `Settings` 寫入；以 `grep -rnE "load_dotenv|Settings\." src/rag --include='*.py'` 無結果，及 `uv run python -m py_compile app.py src/*.py src/rag/*.py` 成功驗證
- [x] 3.3 更新 `CLAUDE.md` 的結構、程式風格段落與語法檢查指令（納入 `src/rag/*.py`），以及 `README.md` 的目錄樹，保留 `README.md` 既有的未提交修改；以執行更新後的語法檢查指令，並比對目錄樹與實際檔案驗證

## 4. 整合驗證

- [x] 4.1 執行語法檢查，並確認 repo 內沒有其他檔案引用舊的建構方式；以指令成功且搜尋無殘留驗證
- [x] 4.2 確認 `.env` 指向可用於測試的 collection 後啟動 Chainlit，兩個主題各問一題並追問一題；驗證串流、狀態訊息、資訊來源與多輪記憶皆正常（會呼叫付費 API 並寫入對話紀錄 Sheet，執行前先取得使用者同意）
