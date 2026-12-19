# Design

## Context

動機見 proposal.md。以下是影響做法的現況：

- `app.py` 在 import 時就執行 `create_rag_service()`，會連線外部服務；若 collection 為空，還會匯入文件並產生 embedding 費用。
- `app.py` 每輪對話結束都會呼叫 `log_to_sheet()`。它會吞掉例外只印出訊息，工作表名稱原本寫死為「第六版 RAG」。
- `sheets_logger.py` 在 import 時讀取環境變數，存成模組常數。
- `index.py` 與 `metadata.py` 各自 import `DATA_DIR`，測試要同時替換兩處。
- collection 名稱固定為 `isrc_rag`，無法用環境變數切換到測試 collection。
- `.gitignore` 的 `data/`、`keys/` 對任何層級都有效，測試資料若放在同名資料夾不會被提交。

規劃時已用暫存腳本，在封鎖對外網路的情況下驗證：

- `MockEmbedding` 加上記憶體版 Qdrant，可完成匯入、主題過濾與類別過濾。
- 同步與非同步的記憶體版 client 資料不互通，非同步查詢會找不到 collection；讓兩者共用內部的 `collections` 後即可正常查詢。
- `MockFunctionCallingLLM` 可驅動現有的 `FunctionAgent` 走完工具呼叫、來源收集與第二輪對話，且 LlamaIndex 全域 `Settings` 未被初始化。
- `stream_chat()` 的串流結束後，`Context` 會再過約 2 個 event loop tick 才結束執行。緊接著送出下一輪會得到 `ContextStateError`。
- `chainlit run` 可以執行一個先替換 `create_rag_service` 與 `log_to_sheet`、再 import `app` 的啟動檔，頁面回應 200。

尚未驗證的是 Playwright 的實際操作，包括元素定位與 Chromium 安裝。

## Goals / Non-Goals

**Goals:**

- `uv run pytest` 在沒有 `.env`、沒有網路的機器上也能通過。
- 沒有明確指定時，任何指令都不會呼叫付費 API 或寫入 Sheet。
- 測試失敗時，看得出是哪一層出錯。

**Non-Goals:**

- 除了將工作表名稱移到環境變數與修復已確認的 bug，不為了測試修改正式程式碼，也不加入測試專用的環境變數分支。
- 不逐字比對 prompt；只確認兩個主題各自使用正確的 prompt 與工具。
- 不測試第三方套件本身的行為，例如 Jina reranker 的排序品質。

## Decisions

### 1. 依「串接了多少真實元件」分層

| 層級 | 真實的部分 | 假的部分 | 執行方式 |
|---|---|---|---|
| unit | 單一模組 | 該模組的所有外部依賴 | `uv run pytest` |
| integration | `src/rag/` 各模組、LlamaIndex、記憶體版 Qdrant | LLM、embedding、reranker | `uv run pytest` |
| e2e 離線 | 瀏覽器、Chainlit、`app.py`，以及 integration 的所有元件 | 同上，加上 Sheets | `uv run pytest tests/e2e` |
| e2e live | 全部 | 無 | `uv run pytest tests/e2e --live` |

`testpaths` 只列 unit 與 integration。原因有二：預設指令不需要安裝 Chromium；Playwright 的同步 API 會佔用執行緒的 event loop，和 `pytest-asyncio` 放在同一個 process 容易互相干擾。

### 2. 目錄與共用元件

```
tests/
├── __init__.py          # 避免被第三方套件的同名 tests package 蓋過
├── conftest.py          # --live 選項
├── fakes.py             # 假 LLM、embedding、reranker、記憶體版 Qdrant、測試文件
├── live_checks.py       # live 測試啟動前的安全檢查
├── unit/
│   ├── conftest.py      # 封鎖對外網路
│   ├── test_network_guard.py
│   ├── test_live_checks.py
│   ├── test_config.py
│   ├── test_topics.py
│   ├── test_metadata.py
│   ├── test_models.py
│   ├── test_index.py
│   ├── test_retrieval.py
│   └── test_sheets_logger.py
├── integration/
│   ├── conftest.py      # 封鎖對外網路、建立索引
│   ├── test_ingestion_retrieval.py
│   └── test_chat_session.py
└── e2e/
    ├── conftest.py      # 啟動與關閉 Chainlit
    ├── fake_app.py      # 離線版啟動檔
    ├── pages.py         # 聊天頁面操作
    ├── test_chat_flow.py
    └── test_live_smoke.py
```

integration 與離線 e2e 共用 `fakes.py`，避免兩套假服務行為不一致。封鎖網路的函式也放在這裡，由兩個 `conftest.py` 各自啟用。測試文件在執行時寫入暫存目錄，不會受 `.gitignore` 的 `data/` 規則影響，也不會用到真實的校內文件。

### 3. 以腳本化的假 LLM 控制情境

假 LLM 依最後一則訊息決定回應：收到指定問題時呼叫工具並帶入指定類別，收到工具結果時回傳固定答案，其他訊息直接回覆。它同時記錄每次收到的訊息，用來確認第二輪真的帶入前文。

所有 `MockEmbedding` 向量都相同，因此只斷言「哪些文件被找到」，不斷言排序。

替代方案：錄製真實 API 回應再重播。更接近真實內容，但 prompt 或模型一改就要重錄，也可能錄到私人文件，故不採用。

### 4. 離線 e2e 以啟動檔替換依賴

`fake_app.py` 先替換 `src.rag.create_rag_service` 與 `src.sheets_logger.log_to_sheet`，再 import `app`，因此 `app.py` 不需修改。假的 `log_to_sheet` 把紀錄寫到暫存檔，供測試確認問題、答案、來源與輪次。

Chainlit 以子行程啟動，使用空閒 port，並等到頁面有回應才開始測試；行程提早結束就立刻失敗並附上輸出。測試只關閉自己啟動的行程。子行程的憑證環境變數一律填入假值；`load_dotenv()` 不會覆寫已存在的變數，所以就算替換失效，也連不到真實服務。

替代方案：讓 `app.py` 讀取 `TEST_MODE`。這會讓正式環境多出一條可能誤觸的路徑，故不採用。

### 5. live 測試需通過多道檢查

沒有 `--live` 時一律 skip。加上後，啟動 app 前先檢查，任一項不符就失敗，不啟動 app：

1. `.env` 的必要變數齊全。
2. 有設定 `E2E_GOOGLE_WORKSHEET_NAME`，且和 `GOOGLE_WORKSHEET_NAME` 不同。測試以它覆寫子行程的 `GOOGLE_WORKSHEET_NAME`，避免污染正式紀錄。
3. `GOOGLE_SHEET_NAME` 指定的 Sheet 可開啟，且有測試用工作表。
4. `isrc_rag` collection 已有資料，避免啟動時觸發匯入。

使用 `--live` 而不是 pytest marker，是因為 `-m` 容易在篩選其他測試時意外選到付費測試。

live 只測兩個主題各一問，其中一個再追問一次。LLM 回覆不固定，因此只斷言回覆非空、知識性問題有資訊來源、測試用工作表新增了對應的紀錄，不比對內容。

工作表名稱缺漏時，和其他 Sheets 設定一樣只印出提示、不寫入，不提供預設值，以免又把名稱寫死在程式裡。

### 6. 以 pytest-asyncio 執行非同步測試

採 `asyncio_mode = "auto"`，避免逐一加標記。多輪測試透過共用的輔助函式讀完串流，並在有時限的條件下等待 `Context` 結束執行，不使用固定秒數的 sleep。

### 7. LLM 失敗時的錯誤處理

workflow 失敗時，事件串流仍會正常結束，例外要 await `handler` 才會丟出，因此 `stream_chat()` 在讀完事件後 await 它。`app.py` 收到例外後將訊息改為固定的錯誤文字，已串流的內容會保留，並略過對話紀錄；原始錯誤只印在 log，不顯示給使用者。

## Risks / Trade-offs

- [假服務和真實服務行為不同，離線測試通過但正式環境壞掉] → 由 live smoke test 補足；升級 LlamaIndex、Qdrant 或模型時執行。
- [共用記憶體版 Qdrant 的 `collections` 依賴套件內部實作] → 集中在 `fakes.py` 一處；`qdrant-client` 已固定版本，升級後若失效會直接報錯。
- [記憶體版 Qdrant 不支援 payload index，測不到缺少索引造成的錯誤] → 以 unit test 確認有建立兩個索引，實際效果由 live 測試涵蓋。
- [live 測試讀取的是 `.env` 指向的 collection，可能是正式資料] → 測試只查詢，並先擋下會觸發寫入的空 collection。
- [Chainlit 升級後頁面結構改變，e2e 失效] → 以按鈕名稱與可見文字定位，不依賴 CSS class。
- [串流剛結束就送出下一輪會得到 `ContextStateError`] → 測試以等待狀態處理。`app.py` 在串流後還有其他 await，一般操作應不受影響；若 e2e 重現，視為既有 bug 回報。


## Migration Plan

部署新版前，先在本機 `.env` 與 Cloud Run 設定 `GOOGLE_WORKSHEET_NAME=第六版 RAG`。舊版會忽略這個變數，因此可以提早設定。若要還原，還原該次 commit 即可。
