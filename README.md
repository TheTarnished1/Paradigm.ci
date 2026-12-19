# Paradigm Stack Assistant

A full-stack AI assistant built with **Next.js, TypeScript, Python (FastAPI), and Neon Postgres**—combining streaming chat, PDF document ingestion and search, web search, and multi-model routing in a single deployable stack.

**Live App:** [paradigm-ci.vercel.app](https://paradigm-ci.vercel.app)

---

## Key Features

- **Streaming AI Chat:** Real-time NDJSON streaming responses with conversation persistence, chat pinning/renaming, stop/regenerate controls, and reply versioning.
- **Document Ingestion & Search:** Upload PDFs (`pypdf`) for automated text extraction and PostgreSQL full-text search across uploaded workspace documents.
- **Multi-Model & Research Support:** Routes requests across Groq and OpenRouter models, with optional web-search augmentation (`ddgs`) and customizable assistant identity/directives.
- **Session Auth & Privacy Controls:** Cookie-based sessions (`SameSite=Lax`) with same-origin request enforcement, temporary non-persisted chats, account data export, and account deletion.
- **Automated Testing & CI:** End-to-end API and app tests (`vercel/api/test_api.py`, `test_app.py`) run via GitHub Actions on pull requests.

---

## Tech Stack

- **Frontend (`vercel/`):** Next.js 16, React 19, TypeScript, Lucide React, `react-markdown` + `remark-gfm`
- **Backend (`vercel/api/`):** Python 3.12+, FastAPI, Pydantic, SQLAlchemy, `psycopg`, `pypdf`, Groq SDK, OpenAI SDK (OpenRouter), DuckDuckGo Search (`ddgs`)
- **Database & Hosting:** Neon Postgres, Vercel (unified Next.js + FastAPI services)
- **Additional Editions (repo root):** Streamlit web prototype (`Ci_app.py`) and Slack Bolt + FAISS RAG bot (`ci_engine.py`, `ci_setup_tools.py`)

---

## Repository Structure

```text
.
├── vercel/                  # Production Next.js + FastAPI full-stack app (deployed to Vercel)
│   ├── app/                 # Next.js App Router pages & layouts
│   ├── components/          # Reusable UI components
│   ├── lib/                 # Client helpers and utilities
│   ├── api/                 # Python FastAPI backend (index.py, _chat.py, _store.py, test_api.py)
│   ├── vercel.json          # Multi-service Vercel routing (/ -> Next.js, /api -> FastAPI)
│   └── README.md            # Detailed Vercel deployment & database guide
├── Ci_app.py                # Streamlit edition
├── store.py                 # Neon Postgres / SQLite persistence layer for root app
├── ci_engine.py             # Slack bot RAG engine (Slack Bolt + LangChain + Groq)
├── ci_setup_tools.py        # FAISS vector-index builder for local PDFs
└── test_app.py              # Test suite for root app
```

---

## Local Development (`vercel/` Full-Stack App)

### Prerequisites
- Python 3.12+
- Node.js 22+
- A disposable PostgreSQL database URL (e.g. a Neon branch) and a `GROQ_API_KEY`

### 1. Install dependencies
```bash
cd vercel
pip install -r api/requirements.txt uvicorn httpx
npm install
```

### 2. Start the FastAPI backend
Set `DATABASE_URL` and `GROQ_API_KEY` in your environment, initialize tables, then run Uvicorn:
```bash
python api/_store.py init-db
cd api && uvicorn index:app --port 8000
```

### 3. Start the Next.js frontend
In a second terminal from `vercel/`:
```bash
npm run dev
```
Open `http://localhost:3000`.

### 4. Run tests
```bash
DATABASE_URL=<throwaway-postgres-url> python api/test_api.py
```

---

## Deployment

See [`vercel/README.md`](./vercel/README.md) for Vercel root-directory configuration, environment variables (`DATABASE_URL`, `GROQ_API_KEY`, optional `OPENROUTER_API_KEY`), and database initialization steps.
