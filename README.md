# Production-Grade RAG on Noisy Enterprise Documents

A retrieval-augmented generation (RAG) system that answers questions about Kubernetes and Databricks
documentation while the vector database also contains unrelated "noise" documents. It includes
input guardrails, a relevance threshold for questions the documents cannot answer, observability
with Logfire, persistent conversation memory, an automated evaluation suite (RAGAS, guardrail tests and a
noise-robustness test), unit tests with continuous integration, and a Docker setup.

**Live demo:** [sweety-rag-assistant.streamlit.app](https://sweety-rag-assistant.streamlit.app) · API: [production-grade-rag-5meq.onrender.com](https://production-grade-rag-5meq.onrender.com/health)  
*Free hosting: the API sleeps after 15 minutes without traffic, so the first answer can take up to a minute.*

---

## Results

| Metric | Before | After |
|---|---|---|
| Guardrail tests (3 attacks + 3 legitimate questions) | 3/6 correct, precision 0.00, recall 0.00 | **6/6 correct, precision 1.00, recall 1.00** |
| Unanswerable questions (not covered by any document) | LLM answered from its own knowledge | Answered with "not found in the documentation", LLM call skipped |
| Noise in the context sent to the LLM (15 golden questions, top 5 chunks) | 0% | 0% |
| Live pipeline run (15 golden questions) | — | 15/15 answered |
| Kubernetes (kind, local) | — | API and UI pods ready; question answered end to end (top score 1.00, 3 LLM calls, ~2,650 tokens, ~14.7 s) |
| RAGAS (faithfulness, answer relevancy, context precision/recall, answer correctness) | *pending* | *pending* |

**How the relevance threshold was chosen** (`evals/noise_eval.py`): for the 15 answerable questions
the best FlashRank score was between 0.885 and 0.999; for 4 unanswerable questions it was at most
0.182. A threshold of 0.5 separates both groups. For the question about NVIDIA GPUs, 3 of the 5
retrieved chunks came from noise documents, which is exactly the case the threshold now catches.

---

## How it works

![Query flow](DOCS/images/query_flow.png)

1. **① User question**: entered in the Streamlit chat UI.
2. **② FastAPI `/query`**: receives the question and a `thread_id` for conversation memory.
3. **③ Guardrail layer 1, LLM classifier** (`gpt-oss-20b`): labels the message as `jailbreak`,
   `off_topic`, `greeting`, `capabilities`, `farewell` or `allowed`. Anything except `allowed` gets a
   fixed reply and never reaches the RAG pipeline.
4. **④ Guardrail layer 2, NeMo Guardrails** (optional, `NEMO_LAYER=true`): Colang rules as a second check.
5. **⑤ Planner** (`gpt-oss-120b`): decides whether the message can be answered from the conversation
   history (conversational) or needs the documentation (technical). For technical questions it
   rewrites the message into a search query.
6. **⑥ Embedding**: the search query is embedded with Gemini (`gemini-embedding-2-preview`, 3072 dimensions).
7. **⑦ Vector search**: Qdrant Cloud returns the 15 most similar chunks.
8. **⑧ Reranking**: FlashRank (a local cross-encoder) scores the 15 chunks against the query and keeps the best 5.
9. **⑨ Relevance check**: if even the best chunk scores below 0.5, the question is treated as not
   covered by the documents. The app answers "not found" and skips the LLM call.
10. **⑩ Responder** (`gpt-oss-120b`, fallback `gpt-oss-20b`): writes the answer from the 5 chunks and
    the conversation history.
11. **⑪ Response**: answer, the steps taken (`thought_process`) and the source chunks.

Conversation memory is stored per `thread_id` in PostgreSQL (Neon) through LangGraph's `PostgresSaver`, so
conversations survive restarts. Without `NEON_DB_URL` the app falls back to in-memory storage.

### Ingestion

![Ingestion flow](DOCS/images/ingestion_flow.png)

Documents (PDF, DOCX, PPTX, HTML, TXT) are parsed with the matching loader, split into chunks of at
most about 1,500 characters, embedded with Gemini and stored in Qdrant together with their source
file and a `source_type` label (`true` or `noisy`). The label is used **only for evaluation**, never
for filtering at query time, so the system has to separate relevant from irrelevant content on its own.

More detail: [DOCS/architecture_diagrams.md](DOCS/architecture_diagrams.md)

---

## What I implemented

- **Multi-format ingestion pipeline**: loaders for PDF (pypdf with pdfplumber fallback), DOCX/PPTX,
  HTML and TXT; paragraph-based chunking; Gemini embeddings with rate-limit back-off; storage in
  Qdrant with source metadata.
- **Agentic RAG pipeline with LangGraph**: planner, retriever and responder nodes with conditional
  routing (conversational vs. technical) and per-thread conversation memory.
- **Two-stage retrieval**: vector search (top 15) followed by local cross-encoder reranking with FlashRank (top 5).
- **Hybrid search (optional, `HYBRID_SEARCH=true`)**: adds BM25 keyword search so exact terms such as
  `backoffLimit` or `concurrencyPolicy` are found even when the embedding misses them; vector and keyword
  results are combined with Reciprocal Rank Fusion before reranking. The keyword index is built in memory
  from the chunks in Qdrant, so no re-indexing is needed. Off by default so its effect can be measured
  separately with the evaluation suite.
- **Relevance threshold**: questions whose best reranked chunk scores below 0.5 get a
  "not found in the documentation" answer without an LLM call.
- **German questions on English documents**: the planner writes the search query in English (the
  embeddings work across languages, but the FlashRank reranker is English-only) and the responder answers
  in the user's language; checked with `evals/german_eval.py` (German versions of five golden questions).
- **Context-only answers**: the responder prompt allows only statements supported by the retrieved
  chunks. If the chunks are on topic but do not contain the answer, it replies that the documentation
  does not cover it instead of answering from the model's general knowledge.
- **Two-layer input guardrails**: an LLM intent classifier (JSON labels, strict parsing, retries,
  logged failures) blocks jailbreaks, attack requests and off-topic messages; NVIDIA NeMo Guardrails
  can be enabled as a second layer.
- **PII redaction**: e-mail addresses, phone numbers, IBANs, card numbers and API keys are masked
  (e.g. `[EMAIL]`) in the question before it reaches the LLM, the memory or the logs, and in the answer
  before it is returned. Rule-based with checksums (IBAN mod-97, Luhn), so technical values such as
  ports, versions and cron schedules are left unchanged and no LLM call is needed.
- **Caching and cost/latency metrics**: repeated questions (same question, same earlier questions,
  same retrieved context) and repeated guardrail checks are answered from an in-memory cache without
  a Groq call. Every `/query` response includes latency, number of LLM calls, input/output tokens and an
  estimated cost at Groq's list prices; `GET /stats` returns running totals since the last restart.
- **LLM client with retries and fallback**: direct Groq client using `gpt-oss-120b`, falling back to
  `gpt-oss-20b` on a second key.
- **FastAPI backend and Streamlit chat UI**, with the steps taken and source chunks returned for every answer.
  The UI shows a permanent notice that answers are AI-generated and can contain mistakes (EU AI Act transparency).
- **GDPR features**: `DELETE /threads/{id}` (right to erasure, also used by the UI's clear button), automatic
  deletion of conversations after `MEMORY_RETENTION_DAYS`, and a data-flow table (see *Data protection*).
- **Persistent conversation memory** in PostgreSQL (Neon) via LangGraph's Postgres checkpointer, with an
  in-memory fallback if the database is unreachable.
- **Production endpoints and access control**: `/health` (liveness), `/ready` (checks Qdrant and required
  keys without calling the LLM) and optional bearer-token authentication for `/query` (`RAG_API_KEY`).
- **Cloud deployment**: the API runs as a Docker container on Render, the chat UI on Streamlit Community
  Cloud; secrets are set in each platform, and the UI authenticates to the API with a bearer token.
- **Local model option (`LLM_PROVIDER=ollama`)**: all LLM calls (guardrail, planner, responder) can run
  on a local Ollama model through its OpenAI-compatible API, so questions never leave the machine.
- **Kubernetes manifests** (`k8s/`): API and UI Deployments with liveness/readiness probes, resource
  limits, non-root user, a HorizontalPodAutoscaler and secrets created from `.env`; run end to end on a local kind cluster.
- **Containerisation**: one Docker image for API and UI, run together with Docker Compose
  (health check, non-root user, secrets passed at runtime).
- **MCP server**: the assistant is available as tools for MCP clients such as VS Code (Copilot) or Claude Desktop:
  `search_docs` (passages with source and relevance score, no LLM call, via a new `/search` endpoint),
  `ask_docs` (full RAG answer) and `api_status`. It is a thin HTTP client of the API, so it works
  with the local or the deployed backend. Tested in VS Code Copilot Chat (Agent mode) with all three tools.
- **Automated tests and CI**: 84 pytest tests (API health and authentication, guardrail classification,
  planner routing, relevance threshold, not-found answer, chunking, `/search` endpoint, MCP tools,
  PII redaction, caching and metrics, hybrid search, GDPR deletion, LLM provider switch) with all external services mocked;
  GitHub Actions runs them and checks the Docker build on every push.
- **Observability with Logfire**: traces for ingestion, guardrails, planning, retrieval, reranking and generation.
- **Evaluation suite**: golden dataset (15 RAG questions, 6 guardrail cases), RAGAS metrics with an
  LLM judge on a separate key, guardrail precision/recall, and a noise-robustness evaluation
  (share of noise chunks in the retrieved context, score separation for unanswerable questions).

---

## Tech stack

| Area | Tools |
|---|---|
| Orchestration | LangGraph, LangChain |
| LLMs | Groq: `openai/gpt-oss-120b` (planner, responder), `openai/gpt-oss-20b` (guardrail classifier, fallback, RAGAS judge); optional local models via Ollama |
| Embeddings | Google Gemini `gemini-embedding-2-preview` |
| Vector database | Qdrant Cloud |
| Retrieval | Vector search, optional BM25 keyword search fused with Reciprocal Rank Fusion |
| Reranking | FlashRank (`ms-marco-TinyBERT-L-2-v2`, runs locally) |
| Guardrails / privacy | LLM intent classifier, NVIDIA NeMo Guardrails (optional), rule-based PII redaction |
| Backend / UI | FastAPI, Streamlit |
| Conversation memory | PostgreSQL (Neon), LangGraph `PostgresSaver` |
| Containers | Docker, Docker Compose, Kubernetes (kind, Kustomize, HPA) |
| Hosting | Render (API), Streamlit Community Cloud (UI) |
| Testing / CI | pytest, GitHub Actions |
| Tool integration | Model Context Protocol (MCP Python SDK v2) |
| Observability | Pydantic Logfire |
| Evaluation | RAGAS, custom guardrail, noise and German-language evaluations |
| Document parsing | pypdf, pdfplumber, unstructured, BeautifulSoup |

---

## Project structure

```
app/
├── main.py                  FastAPI app: auth, PII redaction, guardrails gate, LangGraph pipeline,
│                            /query, /search, /stats
├── health.py                /health and /ready endpoints
├── config.py                Settings (keys, collection, threshold, NeMo, hybrid search and cache switches)
├── agents/                  LangGraph graph, state, nodes (planner, retriever, responder), memory_admin.py (GDPR)
├── gateway/client.py        Groq client with retries and fallback
├── guardrails/              classifier.py (layer 1), rails.py + colang_rules.py (NeMo, layer 2), pii.py
├── ingestion/               loaders, chunker, processor (ingestion CLI)
├── services/cache.py        In-memory cache for repeated questions and guardrail checks
├── services/metrics.py      Per-request latency, token and cost metrics
└── services/retrieval/      Gemini embeddings, Qdrant search, BM25 keyword search (hybrid), FlashRank reranking
ui/app.py                    Streamlit chat UI
evals/
├── app.py                   Streamlit evaluation dashboard (live pipeline, guardrails, RAGAS)
├── golden_dataset.json      15 RAG questions with reference answers + 6 guardrail cases
├── pipeline.py, guardrails_eval.py, metrics.py
├── run_ragas.py             Resumable RAGAS run (CLI)
├── german_eval.py           German questions vs. English originals (golden_dataset_de.json)
└── noise_eval.py            Noise-robustness and threshold evaluation
mcp_server/server.py         MCP server (search_docs, ask_docs, api_status)
tests/                       Unit tests (external services mocked)
.github/workflows/ci.yml     CI: tests + Docker build on every push
k8s/                         Kubernetes manifests (kind), see k8s/README.md
DOCS/                        Architecture diagrams
Dockerfile, docker-compose.yml, requirements-docker.txt
```

---

## Data protection (GDPR / DSGVO)

| Data | Where it goes / is stored | How long |
|---|---|---|
| Question text | PII-redacted first (`[EMAIL]`, `[PHONE]`, `[IBAN]`, `[CARD]`, `[SECRET]`); then sent to Groq (LLM) and Google Gemini (query embedding) | Not stored by this app beyond the items below; provider retention per their API terms |
| Conversation memory | Postgres (Neon) per `thread_id`, redacted text only | Deleted on request (`DELETE /threads/{id}`, also the UI's "Clear History & Memory" button) and automatically after `MEMORY_RETENTION_DAYS` (default 30) |
| Answer cache | In memory of the API process | At most `CACHE_TTL_SECONDS` (default 1 hour), emptied on every restart |
| Traces | Logfire (EU region), redacted question text and pipeline steps | According to the Logfire project's retention setting |
| Documents | Qdrant Cloud (chunks + embeddings) | Until re-ingested or deleted |

- **Right to erasure (Art. 17):** `DELETE /threads/{thread_id}` removes all stored checkpoints of a conversation.
- **Storage limitation (Art. 5):** conversations whose last message is older than `MEMORY_RETENTION_DAYS` are deleted at API startup.
- **Data minimisation:** personal data in questions is masked before it reaches the LLM, the memory or the logs; answers are masked too.
- **Transparency (EU AI Act):** the chat UI permanently states that answers are AI-generated and can be wrong.
- **Not covered here:** Groq and Gemini are US-based services. For production with personal data you would need data processing agreements (DPAs) with the providers, or EU-hosted or self-hosted models (see `LLM_PROVIDER=ollama`).

---

## Getting started

### 1. Requirements
- Python 3.12
- Accounts and API keys: [Groq](https://console.groq.com/keys) (two accounts recommended, see below),
  [Qdrant Cloud](https://cloud.qdrant.io), [Google AI Studio](https://aistudio.google.com/apikey) (Gemini),
  [Logfire](https://logfire.pydantic.dev) (optional)

### 2. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install uv
uv pip install -r requirements.txt
```
`requirements.lock.txt` contains the exact versions this project was tested with.

### 3. Configure
Copy `.env.example` to `.env` and fill in your keys. Groq's free tier has per-minute and per-day
token limits, so a second Groq account is recommended for `GROQ_FALLBACK_API_KEY` and `JUDGE_GROQ`
(the RAGAS judge), which keeps evaluation runs from using up the app's quota.

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Main LLM key (app) |
| `GROQ_FALLBACK_API_KEY` | Fallback key if the main key fails |
| `JUDGE_GROQ` | Key for the RAGAS judge |
| `QDRANT_API_KEY`, `QDRANT_CLUSTER_ENDPOINT` | Qdrant Cloud |
| `GEMINI_API_KEY` | Embeddings |
| `LOGFIRE_TOKEN` | Logfire write token (or run `logfire-cli auth` + `logfire-cli init` locally) |
| `NEON_DB_URL` | Postgres connection string for conversation memory (optional) |
| `RAG_API_KEY` | If set, `/query` requires `Authorization: Bearer <key>` (optional) |
| `RERANK_SCORE_THRESHOLD` | Relevance threshold, default `0.5` |
| `NEMO_LAYER` | `true` to enable NeMo as the second guardrail layer, default `false` |
| `MEMORY_RETENTION_DAYS` | Delete conversations older than this at startup, default `30` (`0` = keep) |
| `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `groq` (default) or `ollama` for a local model, default model `qwen2.5:7b` |
| `HYBRID_SEARCH` | `true` = vector + BM25 keyword search fused with Reciprocal Rank Fusion, default `false` |
| `CACHE_ENABLED`, `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES` | In-memory cache for repeated questions, defaults `true`, `3600`, `500` |

### 4. Get the documents
The documents are not included in this repository because they are third-party content. Copy the
`DATA` folder from the [tutorial repository](https://github.com/d-hackmt/8hr-MARATHON/tree/main/DATA)
into the project root. To keep within the Gemini free tier, this project indexes the 10 smallest noise PDFs:
```powershell
New-Item -ItemType Directory DATA\noisy_small
Get-ChildItem DATA\noisy_data\*.pdf | Sort-Object Length | Select-Object -First 10 | Copy-Item -Destination DATA\noisy_small
```

### 5. Ingest
```bash
python -m app.ingestion.processor DATA/true_data --wipe   # recreates the collection
python -m app.ingestion.processor DATA/noisy_small        # no --wipe: adds to it
```

### 6. Run
```bash
uvicorn app.main:app --reload --reload-dir app --port 8000   # terminal 1: backend
streamlit run ui/app.py                                       # terminal 2: chat UI
```
API documentation: http://127.0.0.1:8000/docs

**Or with Docker** (after ingestion; needs Docker Desktop):
```bash
docker compose up --build
```
Chat UI: http://localhost:8501 · API: http://localhost:8000/docs · Health: http://localhost:8000/health

### 7. Evaluate
```bash
# Windows: set UTF-8 mode first
#   $env:PYTHONUTF8 = "1"
streamlit run evals/app.py --server.fileWatcherType none   # dashboard: live pipeline -> guardrails -> RAGAS
python -m evals.noise_eval                                 # noise robustness + threshold check
python -m evals.run_ragas                                  # resumable RAGAS run (CLI)
python -m evals.german_eval                                # German questions vs. English originals
```
The RAGAS step scores one sample at a time with pauses to stay within Groq's free-tier
limits and takes about 50 minutes. The backend must be running for the live pipeline and guardrail tests.

### 8. Unit tests
```bash
uv pip install -r requirements-dev.txt
pytest
```
The tests mock Groq, Qdrant, Neon and Logfire, so they need no API keys and finish in a few seconds.

### 9. Deploy (free tiers)
The live demo runs on free tiers: the API on [Render](https://render.com), the chat UI on
[Streamlit Community Cloud](https://share.streamlit.io). Qdrant Cloud and Neon stay as they are.

**API on Render**
1. New → Web Service → connect this GitHub repository.
2. Language: **Docker** (Render builds the `Dockerfile`; the API listens on Render's `$PORT`). Instance type: Free.
3. Environment variables: `GROQ_API_KEY`, `GROQ_FALLBACK_API_KEY`, `QDRANT_API_KEY`,
   `QDRANT_CLUSTER_ENDPOINT`, `GEMINI_API_KEY`, `NEON_DB_URL`, `LOGFIRE_TOKEN`, `NEMO_LAYER=false`
   and a random `RAG_API_KEY` (Render's "Generate" button).
4. Health check path: `/health`. After the deploy, `/ready` should report `ok` for Qdrant and both keys.

**Chat UI on Streamlit Community Cloud**
1. Create app → this repository, branch `main`, main file `ui/app.py` (dependencies come from `ui/requirements.txt`).
2. Advanced settings → Python 3.12 → Secrets:
   ```toml
   BACKEND_URL = "https://<your-service>.onrender.com"
   RAG_API_KEY = "<same value as on Render>"
   LOGFIRE_TOKEN = "<your Logfire write token>"
   ```

Every push to `main` redeploys both services; GitHub Actions runs the tests and the Docker build.

### 10. Use it as MCP tools (VS Code or Claude Desktop)
Install the MCP SDK (`uv pip install -r mcp_server/requirements.txt`) and start the backend.

**VS Code (GitHub Copilot Chat):** the repository contains `.vscode/mcp.json`. Open the project in VS Code,
start the server from that file ("Start" above the server entry), then use Copilot Chat in **Agent** mode;
the tools `search_docs`, `ask_docs` and `api_status` appear in its tool list.

**Claude Desktop:** add the server to Claude Desktop's configuration (Settings → Developer → Edit Config, `claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "enterprise-rag-docs": {
      "command": "C:\\path\\to\\project\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\project\\mcp_server\\server.py"],
      "env": {
        "RAG_API_URL": "http://127.0.0.1:8000",
        "RAG_API_KEY": ""
      }
    }
  }
}
```
Restart Claude Desktop; the tools then appear in the chat.
To use the deployed API instead, set `RAG_API_URL` to the Render URL and `RAG_API_KEY` to its key.

### 11. Run with a local model (Ollama)
Install [Ollama](https://ollama.com), then:
```bash
ollama pull qwen2.5:7b
# in .env:  LLM_PROVIDER=ollama   (optional: OLLAMA_MODEL, OLLAMA_BASE_URL)
uvicorn app.main:app --reload --reload-dir app
```
Guardrail, planner and responder then use the local model; embeddings (Gemini) and Qdrant are unchanged.
Small local models are slower and follow the strict prompt less reliably than gpt-oss-120b, so check
the results with the evaluation suite before relying on them.

### 12. Kubernetes (local, kind)
See [`k8s/README.md`](k8s/README.md): create a kind cluster, load the Docker image, create the
`rag-secrets` Secret from `.env`, then `kubectl apply -k k8s/`.

### Cloud mapping (Azure)
The same architecture maps onto Azure services, which many German companies use:

| Component here | Azure equivalent |
|---|---|
| Groq (gpt-oss) / Ollama | Azure OpenAI or Azure AI Foundry models (EU regions) |
| Gemini embeddings | Azure OpenAI embeddings |
| Qdrant Cloud | Azure AI Search (vector + keyword search) or Qdrant on AKS |
| Neon Postgres (memory) | Azure Database for PostgreSQL |
| Render / Docker / kind | Azure Container Apps or Azure Kubernetes Service (AKS) |
| Logfire | Azure Monitor / Application Insights (OpenTelemetry) |
| Secrets in `.env` | Azure Key Vault |

---

## Limitations and next steps

- **The noise set is easy.** The noise documents cover topics far from Kubernetes, and each noise
  PDF is still stored as a single large chunk. A stronger test would add close distractors
  (for example Docker Swarm or Nomad documentation) and split noise PDFs with a recursive chunker.
- **Effect of the context-only prompt is not yet measured.** RAGAS runs for the previous and the
  current prompt are in progress; they are slow because of Groq's free-tier daily limits.
- **The guardrail classifier fails open.** If the classifier cannot produce a label (for example when
  Groq's daily limit is reached), the message is allowed through so the app stays usable; the
  relevance threshold still applies.
- **NeMo adds little with gpt-oss.** It is kept as an optional second layer.
- **Free-tier limits** shape the evaluation (small golden set, pacing, two Groq accounts) and limit how
  many users the app can serve; there is no per-user rate limiting yet.
- **German questions:** the not-found reply that skips the LLM (relevance check failed) is in English.
- **Ollama option:** not evaluated with RAGAS; quality depends on the local model.
- **Free-tier hosting.** The API runs on Render's free instance (512 MB RAM, 0.1 CPU) and sleeps after
  15 minutes without traffic; the first request afterwards takes up to a minute.

---

## Credits

Based on the *Build Enterprise-Grade RAG Applications | LIVE 8-Hour Marathon* by Krish Naik's team
