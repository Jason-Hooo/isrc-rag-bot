# 原寶 (isrc-rag-bot) - 政大原資中心小幫手

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GCP%20Cloud%20Run-4285F4)](https://isrc-rag-bot-185426584977.asia-east1.run.app)
[![Snyk Badge](https://snyk.io/test/github/Jason-Hooo/isrc-rag-bot/badge.svg?targetFile=requirements.txt)](https://snyk.io/worg/jason-hooo/project/288e622b-4878-4657-906e-573a9501eb0d)
[![Project Status: Active](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)

An AI-powered conversational assistant "原寶" (Yuan Bao) built with Retrieval-Augmented Generation (RAG) technology, specifically designed for the **Indigenous Student Resource Center (ISRC) at National Chengchi University**. The system provides warm and friendly assistance to students and faculty in querying campus indigenous resources, scholarships, tuition waivers, housing rights, and cultural activities.

## Demo

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GCP%20Cloud%20Run-4285F4)](https://isrc-rag-bot-185426584977.asia-east1.run.app)

![ISRC RAG Bot Demo](images/isrc-rag-bot-demo.gif)

## Features

- **Dual-Topic Selection**: Users choose between "Campus Resources" (校園資源) or "Indigenous Issues" (原民議題) for focused retrieval
- **Automatic Category Classification**: AI-powered classification of campus resources into 5 categories:
  - Cultural Activities & Community Connections (文化活動與社群連結)
  - Indigenous Student Academic Pathways (原住民族學生升學管道)
  - Scholarships & Administrative Affairs (獎助學金與行政庶務)
  - Learning & Campus Life Support (學習與校園生活支持)
  - Career & Development (職涯與發展)
- **Multi-Turn Conversations**: Built with LlamaIndex AgentWorkflow for context-aware dialogue
- **Intelligent Tool Calling**: AI Agent determines when to use knowledge base retrieval vs. direct conversation
- **Metadata-Based Filtering**: Precise Qdrant vector database filtering using topic and category metadata
- **Streaming Responses**: Real-time token streaming with loading animations
- **Conversation Logging**: Automatic logging to Google Sheets for analytics and improvement

## Tech Stack

- **RAG Framework**: LlamaIndex (AgentWorkflow for multi-turn conversations and tool calling)
- **Language Model (LLM)**: Google Gemini 2.5 Flash (`gemini-2.5-flash`)
- **Embedding Model**: JinaAI (`jina-embeddings-v3`)
- **Reranker Model**: JinaAI (`jina-reranker-v2-base-multilingual`)
- **Vector Database**: Qdrant Cloud
- **Frontend Interface**: Chainlit
- **Conversation Logging**: Google Sheets API (via Service Account)

## Project Structure

```
isrc-rag-bot/
├── .chainlit/             # Chainlit configuration files
├── .github/workflows/     # CI, Terraform plan, and deployment
├── data/                  # Knowledge base source documents (.txt, .pdf, .docx) (create manually)
│   ├── 校園資源/
│   │   ├── 文化活動與社群連結/
│   │   ├── 原住民族學生升學管道/
│   │   ├── 獎助學金與行政庶務/
│   │   ├── 學習與校園生活支持/
│   │   └── 職涯與發展/
│   └── 原民議題/
├── images/                # Demo GIFs
├── infra/                 # Terraform for GCP (see infra/README.md)
│   ├── app/               # Cloud Run service, applied by GitHub Actions
│   └── bootstrap/         # Foundation resources, applied manually
├── keys/                  # Google Cloud Service Account JSON key (create manually)
│   └── google-credentials.json
├── openspec/              # Change-planning artifacts (OpenSpec)
├── public/                # Static resources
├── src/
│   ├── rag/               # RAG core engine
│   │   ├── __init__.py    # Public API
│   │   ├── config.py      # Constants and environment settings
│   │   ├── index.py       # Qdrant connection, document ingestion, index loading
│   │   ├── metadata.py    # Topic/category metadata from document paths
│   │   ├── models.py      # LLM, embedding, reranker, text splitter
│   │   ├── retrieval.py   # Category filtering, fallback, agent tool
│   │   ├── service.py     # Chat sessions and service assembly
│   │   └── topics.py      # Topic definitions and prompts
│   └── sheets_logger.py   # Google Sheets logging module
├── tests/
│   ├── unit/              # Single modules with fake dependencies
│   ├── integration/       # RAG pipeline with fake models and in-memory Qdrant
│   ├── e2e/               # Browser tests against the Chainlit app
│   ├── fakes.py           # Fake models, in-memory Qdrant, sample documents
│   └── live_checks.py     # Safety checks for tests using real services
├── .dockerignore          # Docker ignore file
├── .env                   # Environment variables (create manually)
├── .env.example           # Environment variables template
├── .gitignore
├── .python-version        # Python version used by uv (3.11)
├── app.py                 # Chainlit application frontend
├── chainlit.md            # Chainlit welcome page settings
├── CLAUDE.md              # Repository guidelines for AI coding agents
├── Dockerfile             # Docker configuration
├── LICENSE                # MIT License
├── pyproject.toml         # Project metadata and Python dependencies
├── README.md              # This file
└── uv.lock                # Locked dependency versions (managed by uv)
```

## Configuration

Create a `.env` file in the project root directory with the following environment variables:

```env
# Google Cloud Service Account JSON key file path
# Download the JSON key file from Google Cloud Console and place it in keys/
GOOGLE_APPLICATION_CREDENTIALS=./keys/google-credentials.json

# GCP Project ID
GOOGLE_CLOUD_PROJECT=your-project-id

# Google Cloud region for running Gemini models
GOOGLE_CLOUD_LOCATION=us-central1

# Google Sheet name for conversation logging
GOOGLE_SHEET_NAME=原資智慧服務 AI 機器人回覆蒐集表

# Worksheet (tab) in that sheet where conversations are logged
GOOGLE_WORKSHEET_NAME=第六版 RAG

# Worksheet (tab) used only by the live e2e tests
E2E_GOOGLE_WORKSHEET_NAME=e2e 測試

# JinaAI API Key (for Embedding and Reranker)
JINAAI_API_KEY=your-jinaai-api-key

# Qdrant Cloud connection settings
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key
```

**Important**: Create a `keys/` directory in the project root and place your Google Cloud Service Account JSON key file there as `google-credentials.json`.

## Data Setup

Place any ISRC-related documents in the `data/` directory. Supported formats: `.pdf`, `.docx`, `.txt`.

**Important**: All `.txt` files must be saved in **UTF-8** encoding to avoid character encoding issues with LlamaIndex during embedding generation.

The system automatically generates metadata based on file structure:
- First-level directory determines `topic` metadata (Campus Resources (校園資源) or Indigenous Issues (原民議題))
- Second-level directory (for Campus Resources (校園資源) only) determines `category` metadata (one of 5 categories)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/isrc-rag-bot.git
cd isrc-rag-bot
```

2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it yet.

3. Install dependencies (uv creates `.venv` automatically):
```bash
uv sync
```

## Usage

Start the Chainlit server:

```bash
uv run chainlit run app.py -w
```

The web interface will be available at `http://localhost:8000`.

## Testing

Unit and integration tests run offline and need neither `.env` nor credentials:

```bash
uv run pytest
```

End-to-end tests drive the real Chainlit page in Chromium, with all external services replaced by fakes. Install the browser once, then run them separately:

```bash
uv run playwright install chromium
uv run pytest tests/e2e
```

### Live smoke tests

Live tests use the real Gemini, JinaAI, Qdrant, and Google Sheets services. **They incur API costs**, so they only run with `--live`:

```bash
uv run pytest tests/e2e --live
```

Before running them:

- Fill in every variable in `.env`.
- Add a worksheet (tab) for tests to the Google Sheet named by `GOOGLE_SHEET_NAME`.
- Make sure the `isrc_rag` collection already contains data. The tests only read from it.


## Cloud Deployment

Pushing to `main` runs the tests, builds the image in GitHub Actions, and deploys it to Cloud Run with Terraform. See [infra/README.md](infra/README.md) for the architecture, first-time setup, and rollback.

> On first launch, the system will automatically read all documents under `data/` and build the Qdrant Cloud vector index (this may take some time).

## How It Works

### 1. Topic Selection

Users select one of two topics at the start:
- **Campus Resources 校園資源 (resources)**: Query ISRC practical information including cultural activities, academic pathways, scholarships, housing, career, etc.
- **Indigenous Issues 原民議題 (issues)**: Explore indigenous social issues and stories

### 2. Automatic Category Classification

When "Campus Resources" is selected, the AI automatically classifies questions into one or more of 5 categories and uses Qdrant metadata filters for precise retrieval:
- **Cultural Activities & Community Connections (文化活動與社群連結)**: Cultural activities, clubs, communities
- **Indigenous Student Academic Pathways (原住民族學生升學管道)**: Academic advancement guarantees, government-funded study abroad programs
- **Scholarships & Administrative Affairs (獎助學金與行政庶務)**: Scholarships, tuition waivers, housing rights, ISRC basic information
- **Learning & Campus Life Support (學習與校園生活支持)**: Psychological support, identity changes, Hope Seed Cultivation Program, emergency assistance, academic tutoring
- **Career & Development (職涯與發展)**: Civil service exam information, NCCU civil service lectures, summer work-study

### 3. Metadata-Based Filtering

The system uses Qdrant's Metadata Filters for precise retrieval:
- **Campus Resources (校園資源)**: Filter includes both `topic=resources` and `category` (based on AI-determined classification)
- **Indigenous Issues (原民議題)**: Filter includes only `topic=issues`, no category filtering applied

### 4. Intelligent Tool Calling

The AI Agent determines the nature of questions:
- **Casual greetings**: Direct warm responses without knowledge base retrieval
- **Substantive questions**: Prioritizes `isrc_knowledge_base` tool for retrieval
- **No answer handling**: Gracefully informs when information is unavailable, never hallucinates

### 5. Fallback Mechanism

If insufficient results are found in the specified category, the system automatically falls back to global "Campus Resources" search (removes category filter, keeps topic filter).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

