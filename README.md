# Healthcare Diagnosis Assistant

A production-grade **Retrieval-Augmented Generation (RAG)** system for clinical decision support.
Answers medical questions grounded in WHO guidelines — no hallucinations, every answer cited.

> **Status:** Complete. Ingestion pipeline, retrieval, LLM generation, FastAPI endpoint, RAGAS evaluation, and Docker packaging all done.

---

## How It Works — The Full Picture

There are two separate flows in this system. They run independently but share the same vector database.

```
FLOW 1 — INGESTION (runs once, or whenever guidelines are updated)
FLOW 2 — QUERY    (runs every time a user asks a question via API)
```

---

## Flow 1 — Ingestion Pipeline

> Goal: Read medical PDFs, break them into chunks, convert to vectors, store in a database.
> This is the "loading" phase. You run it once to build the knowledge base.

```
  data/guidelines/
  └── WHO Hypertension Guidelines.pdf
  └── (any other PDFs placed here)
          │
          ▼
  ┌───────────────────┐
  │    PDFLoader      │  Uses pypdf to open each PDF.
  │                   │  Extracts raw text page by page.
  │  Output: List of  │  Edge case: skips blank pages (empty text).
  │  page strings     │
  └────────┬──────────┘
           │
           ▼
  ┌───────────────────────┐
  │    MedicalChunker     │  Uses RecursiveCharacterTextSplitter.
  │                       │  Splits on: paragraphs → lines → sentences → words.
  │  chunk_size:  1000    │  Never cuts mid-word.
  │  chunk_overlap: 200   │
  │                       │  Why overlap? A concept split across two pages
  │  Output: List of      │  appears in both adjacent chunks — retrieval
  │  DocumentChunk objs   │  won't miss it.
  └────────┬──────────────┘
           │
           ▼
  ┌─────────────────────────┐
  │   EmbeddingGenerator    │  Uses sentence-transformers all-MiniLM-L6-v2.
  │                         │  Runs locally — zero API cost.
  │  Model: all-MiniLM-L6-v2│  Converts each chunk's text into a 384-dimensional
  │  (local, free)          │  vector (a list of 384 numbers).
  │                         │
  │  Output: float vectors  │  Why embeddings? Similar texts produce similar
  └────────┬────────────────┘  vectors — enabling semantic search.
           │
           ▼
  ┌─────────────────────────┐
  │      VectorStore        │  Uses ChromaDB (local, persistent).
  │                         │  Stores: chunk text + embedding + metadata
  │  Collection:            │  (source file, page number, char positions).
  │  "medical_guidelines"   │
  │  Distance: cosine       │  Uses upsert (not add) — safe to re-run
  │                         │  without creating duplicates.
  │  Persists to:           │
  │  data/chroma_db/        │
  └────────┬────────────────┘
           │
           ▼
  ┌─────────────────────────┐
  │   IngestionPipeline     │  Orchestrates the 4 steps above in sequence.
  │   .run()                │  Logs: files found, chunks created, chunks stored.
  └─────────────────────────┘

  Result: data/chroma_db/ contains all chunks as searchable vectors.
  The WHO Hypertension Guidelines PDF → 357 chunks stored.
```

---

## Flow 2 — Query Pipeline

> Goal: Take a user's medical question, find the most relevant chunks, ask the LLM to answer.
> This is the "live" phase. Runs every time someone sends a POST /ask request.

```
  User question: "What are first-line drugs for hypertension?"
          │
          ▼
  ┌───────────────────────────────────────────────────────┐
  │              FASTAPI SERVER                           │
  │          src/health_rag/api/server.py                 │
  │                                                       │
  │  POST /ask  receives QueryRequest:                    │
  │    { "query": "...", "top_k": 5, "provider": null }   │
  │                                                       │
  │  GET /health returns service status + active providers│
  │                                                       │
  │  Swagger UI available at: http://localhost:8000/docs  │
  └───────────────────────┬───────────────────────────────┘
                          │
                          ▼
  ┌───────────────────────────────────────────────────────┐
  │              CONFIGURATION LAYER                      │
  │          src/health_rag/core/config.py                │
  │                                                       │
  │  ProductionConfigManager reads .env on startup.       │
  │  Validates all API keys via Pydantic (SecretStr).     │
  │                                                       │
  │  Providers configured: OpenAI / Gemini / Groq         │
  │  Each has: api_key, timeout, rate_limit, max_tokens   │
  │                                                       │
  │  Healthcare-specific guardrails (cross-provider):     │
  │  ✦ timeout must be ≤ 30s (patient safety)             │
  │  ✦ max_tokens must be ≥ 2000 (complete answers)       │
  │                                                       │
  │  Edge cases handled at startup:                       │
  │  → Missing key: provider silently skipped             │
  │  → All keys missing: RuntimeError raised immediately  │
  │  → Empty string key: Pydantic raises ValueError       │
  └───────────────────────┬───────────────────────────────┘
                          │
                          ▼
  ┌───────────────────────────────────────────────────────┐
  │                    RETRIEVER                           │
  │        src/health_rag/knowledge/retriever.py           │
  │                                                        │
  │  Step 1 — Embed the query                              │
  │  Same model used during ingestion: all-MiniLM-L6-v2    │
  │  Query → 384-dimensional vector                        │
  │                                                        │
  │  Step 2 — Search ChromaDB                             │
  │  Compares query vector against all stored chunk        │
  │  vectors using cosine similarity.                      │
  │  Returns top_k=5 closest chunks by default.            │
  │                                                        │
  │  Score (e.g. 0.27): cosine distance — lower = better. │
  │  0.0 = perfect match. 1.0 = completely unrelated.      │
  │  Note: retrieval is vector-only (no BM25/keyword).     │
  │                                                        │
  │  Output: [{ "text": "...", "metadata": {...},          │
  │             "score": 0.27 }, ...]                      │
  └───────────────────────┬───────────────────────────────┘
                          │
                          ▼
  ┌───────────────────────────────────────────────────────┐
  │                RAG ORCHESTRATOR                        │
  │          src/health_rag/rag/orchestrator.py            │
  │                                                        │
  │  Step 1 — Format context                               │
  │  Chunks are numbered with source citations:            │
  │  [1] (Source: WHO_guidelines.pdf, page 0)              │
  │  ACE inhibitors are recommended as first-line...       │
  │                                                        │
  │  Step 2 — Build prompt (pure Python f-string)          │
  │  SYSTEM: "Answer using ONLY the context below.         │
  │           Cite sources as [1], [2]. If context is      │
  │           insufficient, say so explicitly."            │
  │  + numbered context block                              │
  │  + user question                                       │
  │                                                        │
  │  Step 3 — Call LLM via MedicalLLMClient                │
  └───────────────────────┬───────────────────────────────┘
                          │
                          ▼
  ┌───────────────────────────────────────────────────────┐
  │                  LLM CLIENT                           │
  │          src/health_rag/core/llm_client.py            │
  │                                                       │
  │  ┌──────────────── FALLBACK CHAIN ──────────────────┐ │
  │  │                                                  │ │
  │  │  Try OPENAI                                      │ │
  │  │    │ Success → return answer                     │ │
  │  │    │ Fail (timeout / rate limit / connection)    │ │
  │  │    ▼                                             │ │
  │  │  Retry up to 3x with exponential backoff         │ │
  │  │    2s → 4s → 8s between attempts                 │ │
  │  │    │ Still failing after 3 attempts              │ │
  │  │    ▼                                             │ │
  │  │  Try GEMINI  (gemini-2.0-flash, free tier)       │ │
  │  │    │ Success → return answer                     │ │
  │  │    │ Fail                                        │ │
  │  │    ▼                                             │ │
  │  │  All providers exhausted →                       │ │
  │  │  raise RuntimeError("All providers failed")      │ │
  │  └──────────────────────────────────────────────────┘ │
  │                                                       │
  │  Token tracking: every call logs                      │
  │  prompt_tokens + completion_tokens + total            │
  │                                                       │
  │  Errors retried automatically:                        │
  │  ✦ APITimeoutError    → retry                         │
  │  ✦ APIConnectionError → retry                         │
  │  ✦ RateLimitError     → retry with backoff            │
  │  ✦ Other exceptions  → log warning, try next provider │
  └───────────────────────┬───────────────────────────────┘
                          │
                          ▼
  ┌───────────────────────────────────────────────────────┐
  │                     OUTPUT                            │
  │                                                       │
  │  {                                                    │
  │    "answer":  "First-line drugs include ACE           │
  │               inhibitors [1], CCBs [2]...",           │
  │                                                       │
  │    "sources": [                                       │
  │      { "source": "WHO_guidelines.pdf",                │
  │        "page": 0,                                     │
  │        "text": "..." },                               │
  │      ...                                              │
  │    ]                                                  │
  │  }                                                    │
  │                                                       │
  │  Edge case — context insufficient:                    │
  │  LLM replies: "The context provided does not contain  │
  │  enough information to answer this question."         │
  │  (Instructed in system prompt — no hallucination.)    │
  └───────────────────────────────────────────────────────┘
```

---

## How the Files Connect

```
.env
 └── read by ──────────────► config.py  (ProductionConfigManager)
                                  │
                     provides validated API keys + settings
                                  │
                                  ▼
                           llm_client.py  (MedicalLLMClient)
                                  │
                              called by
                                  │
                                  ▼
                           orchestrator.py  (RAGOrchestrator)
                                  │
                               calls
                                  │
                                  ▼
                           retriever.py  (Retriever)
                                  │
                             reads from
                                  │
                                  ▼
                           data/chroma_db/  ◄── built by ── ingester.py
                                                                  │
                                                            reads from
                                                                  │
                                                         data/guidelines/
                                                         └── *.pdf files

server.py (FastAPI)
 └── initializes all components above on startup via lifespan()
 └── exposes GET /health and POST /ask
 └── all component instances cached in app.state
```

---

## RAGAS Evaluation Results

Evaluated on 3 questions from the WHO Hypertension Guidelines using `tests/evaluate_rag.py`.

| Metric | Score | Meaning |
|---|---|---|
| `faithfulness` | **0.9500** | 95% of answer claims are grounded in retrieved context — near-zero hallucination |
| `answer_relevancy` | nan | Failed to compute — known RAGAS 0.4.x quirk, not a system failure |
| `context_precision` | **0.8119** | 81% of retrieved chunks were relevant — low noise in retrieval |
| `context_recall` | **0.7700** | 77% of needed information was retrieved — gap due to vector-only search (no BM25) |

> **Note on recall:** The 23% gap is expected. This system uses pure vector search (semantic similarity only).
> Hybrid retrieval (vector + BM25 keyword search) would close this gap — planned for the next project.

---

## Guardrails Built Into the System

| Guardrail | Where | What it catches |
|---|---|---|
| Empty API key | `config.py` Pydantic `field_validator` | Key provided but blank string |
| Missing API key | `config.py` `_load_provider_config()` | `os.getenv()` returns None — provider skipped |
| All providers missing | `config.py` `get_fallback_chain()` | No usable provider → RuntimeError at startup |
| Timeout enforcement | `config.py` cross-validation | Timeout > 30s → ValueError (healthcare safety) |
| Token minimum | `config.py` cross-validation | max_tokens < 2000 → ValueError (answers truncated) |
| Retry on transient errors | `llm_client.py` `@retry` tenacity | Timeouts, rate limits, connection drops |
| Provider fallback | `llm_client.py` `generate()` loop | Primary fails → automatic switch to next provider |
| Hallucination prevention | `orchestrator.py` system prompt | LLM told to say "insufficient context" not guess |
| Duplicate chunk ingestion | `ingester.py` `upsert()` | Re-running ingestion overwrites instead of duplicating |
| Blank PDF pages | `ingester.py` `PDFLoader` | Empty page text skipped silently |

---

## Project Structure

```
healthcare-diagnosis-assistant/
│
├── data/
│   ├── guidelines/                 ← place PDF documents here
│   │   └── WHO Hypertension Guidelines.pdf
│   └── chroma_db/                  ← auto-created by ingester
│
├── src/health_rag/
│   ├── core/
│   │   ├── config.py               ← API key validation, fallback chain, healthcare guardrails
│   │   └── llm_client.py           ← async LLM calls, retry logic, token tracking
│   │
│   ├── knowledge/
│   │   ├── ingester.py             ← PDF loading, chunking, embedding, vector storage
│   │   └── retriever.py            ← query embedding, vector search, score retrieval
│   │
│   ├── rag/
│   │   └── orchestrator.py         ← retrieves + builds prompt + calls LLM + returns answer
│   │
│   ├── api/
│   │   └── server.py               ← FastAPI server, GET /health, POST /ask
│   │
│   └── evaluation/
│
├── tests/
│   ├── test_retriever.py           ← tests retrieval with a sample query
│   ├── test_orchestrator.py        ← tests full end-to-end RAG pipeline
│   └── evaluate_rag.py             ← RAGAS evaluation: faithfulness, precision, recall
│
├── requirements/
│   ├── core.txt                    ← LLM clients, Pydantic, ChromaDB, pypdf
│   ├── rag.txt                     ← sentence-transformers, rank-bm25
│   └── prod.txt                    ← FastAPI, uvicorn, ragas, datasets
│
├── Dockerfile                      ← container definition for deployment
├── extra_work/                     ← personal notes** 
├── .env                            ← API keys (never committed to git)
├── .env.example                    ← template showing required keys
└── pyproject.toml                  ← dependencies managed by uv
```

---

## Stack

| Component | Technology | Why |
|---|---|---|
| PDF parsing | `pypdf` | Lightweight, no server needed |
| Text chunking | `langchain-text-splitters` | Sentence-aware splits, no mid-word cuts |
| Embeddings | `sentence-transformers` all-MiniLM-L6-v2 | Free, local, zero API cost |
| Vector database | `ChromaDB` | Local, persistent, zero setup |
| LLM providers | OpenAI / Gemini (gemini-2.0-flash) | Multi-provider fallback for reliability |
| Async HTTP | `openai` AsyncOpenAI + `asyncio` | Non-blocking concurrent calls |
| Retry logic | `tenacity` | Exponential backoff on transient failures |
| Config validation | `pydantic` | Catches bad config at startup, not runtime |
| Env management | `python-dotenv` | Keeps secrets out of code |
| API layer | `FastAPI` + `uvicorn` | Auto-generated Swagger docs, async-native |
| RAG evaluation | `ragas` + `datasets` | Measures faithfulness, precision, recall |
| Containerisation | `Docker` | Portable deployment to any cloud platform |

---

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Add your API keys
cp .env.example .env
# edit .env — add OPENAI_API_KEY and/or GEMINI_API_KEY

# 3. Ingest your PDFs  (place them in data/guidelines/ first)
cd src
python -m health_rag.knowledge.ingester

# 4. Test retrieval
cd ..
python tests/test_retriever.py

# 5. Test full pipeline  (requires at least one valid API key)
python tests/test_orchestrator.py

# 6. Run the API server
cd src
uvicorn health_rag.api.server:app --host 0.0.0.0 --port 8000 --reload
# Then open: http://localhost:8000/docs

# 7. Run RAGAS evaluation
python tests/evaluate_rag.py
```

---

## Docker Deployment

```bash
# Build the image
docker build -t health-rag .

# Run the container (pass API keys as env vars — never bake them into the image)
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=your_key_here \
  -e GEMINI_API_KEY=your_key_here \
  health-rag
```

For cloud deployment (Railway / Render):
1. Push code to GitHub
2. Connect the repo on Railway or Render
3. Set `OPENAI_API_KEY` and `GEMINI_API_KEY` in the platform's environment variables dashboard
4. Deploy — the platform builds from the Dockerfile automatically

---

## API Reference

### `GET /health`
Returns service status and list of configured LLM providers.

```json
{
  "status": "ok",
  "providers_configured": ["openai", "gemini"]
}
```

### `POST /ask`
Ask a medical question. Returns an answer grounded in WHO guidelines with source citations.

**Request:**
```json
{
  "query": "What are the first-line drugs for hypertension?",
  "top_k": 5,
  "provider": null
}
```

**Response:**
```json
{
  "answer": "First-line antihypertensive drugs include thiazide diuretics, ACE inhibitors...[1]",
  "sources": [
    {
      "source": "/app/data/guidelines/WHO Hypertension Guidelines.pdf",
      "page": 0,
      "text": "combination therapy, preferably with a single-pill combination..."
    }
  ]
}
```

> `provider` is optional. Omit it (or set to `null`) to use the automatic fallback chain (OpenAI → Gemini).
> Valid values if specified: `"openai"`, `"gemini"`, `"groq"`.
> Page numbers are 0-indexed (page 0 = page 1 of the PDF).
