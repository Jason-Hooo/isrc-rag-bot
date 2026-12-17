# Design

## Context

動機見 proposal.md。以下是影響做法的現況：

- `_init_settings()` 寫入全域 `Settings`，`_build_index()`、`as_query_engine()` 與 `FunctionAgent` 再隱性讀取，依賴關係在函式簽名上看不出來。
- `app.py` 在 import 時建立 `base_service`，它只被用來呼叫 `new_session()`，自己的 agent 從未使用。
- `search_isrc_knowledge` 混合了類別驗證、filter、fallback 與狀態通知，「查詢並通知」的程式碼重複出現。
- 目前沒有測試，搬移時必須另外和重構前的版本比對行為。
- 已離線驗證（mock 模型加上記憶體版 Qdrant）：`from_documents()`、`from_vector_store()`、`as_query_engine()` 明確傳入 `embed_model`、`transformations`、`llm` 後可正常檢索，且 `Settings` 的 LLM 與 embedding 始終未被初始化。

## Goals / Non-Goals

**Goals:**

- 每個模組只有一個修改理由，依賴方向單向、無循環。
- 除組裝入口與其呼叫的建立函式外，其他程式碼不讀環境變數、不建立外部 client。
- 檢索工具與 session 不需連線外部服務即可建構。

**Non-Goals:**

- 不為 LLM、向量庫建立自訂抽象介面；直接使用 LlamaIndex 既有型別。
- 不引入 DI 框架或設定檔系統。
- 不建立自動化測試，也不新增測試依賴。
- 不合併 `app.py` 的 `TOPICS` 等 UI 文案。

## Decisions

### 1. 以 package 拆分

| 模組 | 職責 | 依賴的內部模組 |
|---|---|---|
| `config.py` | 模型與檢索常數、`DATA_DIR`、`RAGConfig.from_env()` | 無 |
| `topics.py` | `Topic` dataclass、兩個主題的定義、類別、prompt 文字 | 無 |
| `metadata.py` | 檔案路徑轉 topic／category metadata | `config`、`topics` |
| `models.py` | 建立 LLM、embedding、reranker、splitter | `config` |
| `index.py` | Qdrant client、文件匯入、payload index、載入或建立索引 | `config`、`metadata` |
| `retrieval.py` | filter、類別檢索與 fallback、包裝成 `FunctionTool` | `config`、`topics` |
| `service.py` | `MultiTurnRAGService`、`RAGServiceFactory`、`create_rag_service()` | 以上模組 |

`__init__.py` 只匯出 `MultiTurnRAGService` 與 `create_rag_service`，維持 `from src.rag import ...` 的路徑。

替代方案：在 `src/` 下平鋪多個檔案。這會讓 RAG 內部模組與 `sheets_logger.py` 混在一起，也無法標示哪些是對外 API，故不採用。

### 2. 明確注入，不使用全域 `Settings`

`create_rag_service()` 是唯一的組裝入口：讀取設定，建立模型與索引，回傳 `RAGServiceFactory`。factory 持有共用的 index 與 LLM，`new_session(topic)` 建立 `MultiTurnRAGService` 並注入依賴。

- `load_dotenv()` 只留在 `app.py`，它原本就在 import `src.rag` 之前執行。
- `RAGConfig` 為 frozen dataclass，沿用現有的缺漏檢查順序與錯誤訊息。API key 欄位設 `repr=False`，避免被印出。
- 以 `splitter` 作為 `transformations` 傳入 `from_documents()` 與 `from_vector_store()`，對應原本的 `Settings.text_splitter`。

替代方案：保留 `Settings`，只搬移檔案。改動較小，但隱性耦合仍在。

### 3. reranker 維持每個 session 一個

factory 注入的是 `reranker_factory`，而非共用實例。`JinaRerank` 內部持有 HTTP session，共用會改變併發行為，不屬於這次重構。

### 4. 主題差異以資料表示

`Topic` 包含 `key`、`directory`、`routing_prompt`、`tool_description`、`search_status` 與 `categories`（原民議題為空）。檢索流程依「主題是否有類別」判斷，不再比對主題名稱。

兩個主題的查詢流程統一為：

1. 從傳入的類別中留下該主題支援的項目。
2. 沒有有效類別時，直接做主題全域搜尋。
3. 有有效類別時先限縮搜尋，無來源才退回主題全域搜尋。

原民議題沒有類別，必定走第 2 步，與現況相同。

未知主題改為丟出 `ValueError`。現況會默默套用校園資源的 prompt，再以不存在的主題過濾；UI 只會送出兩個固定值，正常操作碰不到這個差異。

### 5. 狀態通知維持可替換的 callback

`app.py` 每輪會重設 `chat_session.status_callback`，因此 session 保留這個屬性，並以轉接函式傳給檢索工具。檢索模組只認得「接收字串的 async 函式」，不認得 Chainlit。

### 6. 逐步搬移，每步與重構前比對

用 `git mv` 將 `rag.py` 移入 package，再逐一抽出模組。每一步都以暫存腳本，比對新程式碼與重構前 `rag.py`（由 git 取出到 repo 外的暫存目錄）的輸出。prompt、工具描述與工具參數 schema 必須逐字相同，因為它們直接影響 LLM 行為，改錯也不會報錯。

暫存腳本使用假物件或 mock 模型，不連線外部服務，也不提交到 repo。

## Risks / Trade-offs

- [`DATA_DIR` 因檔案多一層目錄而指錯位置] → 改用 `parents[2]`，並以暫存腳本確認它等於 repo 根目錄下的 `data/`。
- [`src/rag.py` 與 `src/rag/` 並存時，import 會優先取 package] → 以 `git mv` 一次移入，不留舊檔。
- [漏傳依賴時，LlamaIndex 會退回全域預設模型] → 以暫存腳本確認檢索後 `Settings` 的 LLM 與 embedding 未被初始化。
- [離線比對無法涵蓋真實的 Gemini、Jina、Qdrant] → 最後以測試用憑證手動跑兩個主題。collection 為空時啟動會觸發匯入與 embedding 費用，執行前先確認連到哪個 collection。
- [沒有回歸測試，日後改動只能靠手動檢查] → 接受此取捨；拆分後各模組可獨立執行，需要時再補測試。
- [檔案變多] → 各模組職責單一，並在 `CLAUDE.md` 說明對應位置。

## Migration Plan

照一般流程部署，不需資料遷移。若有問題，還原該次 commit 即可，Qdrant 資料與環境變數都不受影響。
