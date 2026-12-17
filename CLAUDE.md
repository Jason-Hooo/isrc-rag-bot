# Repository Guidelines

## Project Structure & Module Organization

`app.py` is the Chainlit entry point and owns chat sessions, streaming responses, and source display. `src/rag/` builds the LlamaIndex/Qdrant retrieval workflow; `src/sheets_logger.py` records conversations in Google Sheets. Chainlit settings and translations live in `.chainlit/`, UI assets in `public/`, and the demo GIF in `images/`. Put local knowledge documents under `data/校園資源/<category>/` or `data/原民議題/`; `data/` and service-account files in `keys/` are intentionally ignored by Git. `openspec/` holds change-planning artifacts, not application code.

Modules in `src/rag/`:

- `config.py`: model and retrieval constants, `DATA_DIR`, and `RAGConfig.from_env()`.
- `topics.py`: per-topic directory, prompts, tool description, and categories. Add or change a topic here.
- `metadata.py`: derives topic/category metadata from document paths.
- `models.py`: creates the LLM, embedding model, reranker, and text splitter.
- `index.py`: connects to Qdrant, ingests documents, and loads the index.
- `retrieval.py`: metadata filters, category search with fallback, and the agent tool.
- `service.py`: chat sessions and `create_rag_service()`, which wires everything together.

## Build, Test, and Development Commands

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) for dependency management. From the repository root:

```bash
uv sync
cp .env.example .env
uv run chainlit run app.py -w
```

Fill in `.env` and provide the Google credentials file before starting; the app connects to external services during initialization. Add or remove dependencies with `uv add` / `uv remove`, and commit `pyproject.toml` and `uv.lock` together. `uv run python -m py_compile app.py src/*.py src/rag/*.py` checks Python syntax. `docker build -t isrc-rag-bot:v1 .` builds the deployment image; see `README.md` for the container run command and required credential mount.

## Coding Style & Naming Conventions

Follow the existing Python style: four-space indentation, `snake_case` for functions and variables, and `UPPER_SNAKE_CASE` for module constants. Keep asynchronous Chainlit handlers in `app.py` and retrieval logic in `src/rag/`. Pass models and clients in as arguments; do not write to LlamaIndex's global `Settings`. Preserve the Chinese topic and category directory names because `src/rag/metadata.py` derives metadata from those paths. No formatter or linter is configured; keep imports and whitespace tidy in touched code.

## Testing Guidelines

There is no committed test suite or coverage threshold. For changes to retrieval, verify topic/category filtering and fallback behavior with representative local documents or isolated tests using mocked external clients. If adding automated tests, place them in `tests/` and name files `test_*.py`; document any new test dependency and command in the pull request. Run the syntax check above before submitting.

## Commit & Pull Request Guidelines

At the end of every task that changes files, give the user a commit message for that work:

- Conventional Commits format, in English, e.g. `feat: add topic filter`.
- A single line only: no body and no footer.
- The user is the sole author. Never add `Co-Authored-By`, "Generated with", or any other AI attribution to commits or pull requests.

Recent commits use prefixes such as `feat:`, `fix(qdrant):`, `docs:`, `refactor:`, and `chore:`; use a short imperative subject in that style. In pull requests, describe the user-visible change, configuration or data migrations, and verification performed. Link related issues and include screenshots or a short recording for Chainlit UI changes.

## Security & Configuration

Never commit `.env`, `keys/`, conversation logs, or private source documents. Start from `.env.example`, and use test credentials and data when checking Qdrant, Google Cloud, JinaAI, or Sheets integrations.
