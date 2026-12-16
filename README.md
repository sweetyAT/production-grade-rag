# Production-Grade RAG on Noisy Enterprise Documents

**Problem.** A documentation assistant should answer questions about Kubernetes and Databricks, but the
vector database also contains unrelated "noise" documents, users ask questions the documents cannot
answer, and some messages are attacks or contain personal data.

**Approach.** An agentic RAG pipeline (LangGraph) with two-stage retrieval, a measured relevance
threshold, context-only answers and input guardrails, plus what it takes to run it in production:
evaluation, observability, data protection, cost tracking, CI and deployment on Render and Kubernetes.

**Live demo:** [sweety-rag-assistant.streamlit.app](https://sweety-rag-assistant.streamlit.app) · API: [production-grade-rag-5meq.onrender.com](https://production-grade-rag-5meq.onrender.com/health)  
*Free hosting: the API sleeps after 15 minutes without traffic, so the first answer can take up to a minute.*

---

## Results

| Metric | Before | After |
|---|---|---|
| Guardrail tests (3 attacks + 3 legitimate questions) | 3/6 correct, precision 0.00, recall 0.00 | **6/6 correct, precision 1.00, recall 1.00** |
| Output rail, NeMo self-check (4 unsafe + 4 normal answers) | — | **8/8 correct, precision 1.00, recall 1.00** |
| Unanswerable questions (not covered by any document) | LLM answered from its own knowledge | Answered with "not found in the documentation", LLM call skipped |
| Semantic cache threshold (6 rephrasings vs. 6 look-alike questions, cosine similarity) | — | rephrasings 0.88–0.93, look-alikes up to 0.93 (HPA vs. VPA): no safe threshold, **cache kept off** |
| Score separation (FlashRank top score) | — | answerable 0.885–0.999 vs. unanswerable ≤ 0.182 → threshold 0.5 |
| Noise in the context sent to the LLM (15 golden questions, top 5 chunks) | 0% | 0% |
| Live pipeline run (15 golden questions) | — | 15/15 answered |
| German questions on English documents (5 golden questions in German) | 0/5 pass the relevance check (English-only reranker) | **5/5 answered in German** (planner searches in English); German off-topic question refused |
| RAGAS, 15 golden questions (judge `gpt-oss-20b` sees 5 chunks × up to 1,500 characters) | judge saw 2 × 300 characters: faithfulness 0.19, context recall 0.22 | **faithfulness 0.88, answer relevancy 0.78, context precision 0.70, context recall 0.84, answer correctness 0.61**; 14/15 questions retrieved ¹ |
| Latency (15 golden questions, server-side) | — | **p50 3.3 s, p95 11.5 s**; slowest stage: responder (avg 2.5 s), then search (1.3 s), reranking 0.09 s |
| Cost (15 golden questions, Groq list prices) | — | ~3 LLM calls and ~4,000 tokens per question, **< $0.001 per question** |
| Kubernetes (kind, local) | — | API and UI pods ready; answered end to end (top score 1.00, 3 LLM calls, ~2,650 tokens, ~14.7 s) |

¹ Answers collected on 13 Dec 2026. Two samples account for most of the gap: one how-to question was routed as
conversational and answered without retrieval (faithfulness 0), and one question about an exact example name
(`job-wq-2`) retrieved related but wrong chunks (context recall 0). Answer correctness is also lowered by short,
correct answers compared with longer reference answers. The "before" column is the same answers scored with the
judge context cut to 2 × 300 characters. Two earlier runs were not valid measurements (shared conversation
memory, substituted reference contexts); see [DOCS/evaluation.md](DOCS/evaluation.md#ragas).

Details and how to reproduce: [DOCS/evaluation.md](DOCS/evaluation.md).

---

## How it works

![Query flow](DOCS/images/query_flow.png)

1. **① User question**: from the Streamlit chat UI or an MCP client (e.g. VS Code Copilot).
2. **② FastAPI `/query`**: receives the question and a `thread_id` for conversation memory, and masks
   personal data (e-mail, phone, IBAN, card numbers, API keys) before anything else sees it.
3. **③ Input guardrail, LLM classifier** (`gpt-oss-20b`): labels the message as `jailbreak`,
   `off_topic`, `greeting`, `capabilities`, `farewell` or `allowed`. Anything except `allowed` gets a
   fixed reply and never reaches the RAG pipeline. (NeMo can be added as a second input layer with
   `NEMO_LAYER=true`; with gpt-oss models it adds little, see *Optional and experimental*.)
4. **④ Planner** (`gpt-oss-120b`, LangGraph): decides whether the message can be answered from the
   conversation history (conversational) or needs the documentation (technical). For technical questions
   it rewrites the message into a search query in English (also for German questions).
5. **⑤ Embedding and vector search**: the query is embedded with Gemini (`gemini-embedding-2-preview`,
   3072 dimensions) and Qdrant Cloud returns the 15 most similar chunks (optionally fused with BM25
   keyword search, `HYBRID_SEARCH=true`).
6. **⑥ Reranking**: FlashRank (a local cross-encoder) scores the 15 chunks against the query and keeps the best 5.
7. **⑦ Relevance check**: if even the best chunk scores below 0.5, the question is treated as not
   covered by the documents. The app answers "not found" and skips the LLM call.
8. **⑧ Responder** (`gpt-oss-120b`, fallback `gpt-oss-20b`): writes the answer only from the 5 chunks,
   in the user's language; earlier questions are used to understand follow-ups. Repeated questions
   with the same context are served from a cache.
9. **⑨ Output rail** (optional, `NEMO_OUTPUT_RAIL=true`): NVIDIA NeMo Guardrails self-checks the answer
   and replaces unsafe answers with a refusal.
10. **⑩ PII redaction of the answer**: personal data the model might repeat is masked.
11. **⑪ Response**: answer, the steps taken (`thought_process`), the source chunks and per-request
    metrics (latency per stage, tokens, estimated cost).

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

## What I built

**Retrieval and answer quality**
- Multi-format ingestion (PDF, DOCX/PPTX, HTML, TXT), paragraph chunking, Gemini embeddings, Qdrant with source metadata.
- LangGraph pipeline: planner, retriever and responder with conditional routing (conversational vs. technical).
- Two-stage retrieval: vector search (top 15) and local cross-encoder reranking with FlashRank (top 5).
- Relevance threshold (0.5, chosen from measured score separation): uncovered questions get "not found" without an LLM call.
- Context-only answers: the responder may only state what the retrieved chunks support and says when the documentation does not cover something.
- German questions on English documents: the planner searches in English, the responder answers in the user's language.

**Safety and data protection**
- Input guardrail: LLM intent classifier (strict JSON labels, retries) for jailbreaks, attacks and off-topic messages.
- Output guardrail: NVIDIA NeMo Guardrails "self check output" rail blocks answers with harmful instructions,
  secrets, personal data or a revealed system prompt (`NEMO_OUTPUT_RAIL=true`, one extra LLM call per answer).
- PII redaction (e-mail, phone, IBAN with mod-97, card numbers with Luhn, API keys) in questions and answers.
- GDPR: `DELETE /threads/{id}` (right to erasure, also behind the UI's clear button) and automatic deletion after `MEMORY_RETENTION_DAYS`.
- EU AI Act transparency: the chat UI permanently states that answers are AI-generated and can be wrong.

**Cost, latency and operations**
- Per-request metrics: server-side latency with per-stage times (guardrails, planner, search, rerank, responder,
  output rail), LLM calls, tokens and estimated cost; `GET /stats` adds p50/p95 latency and average stage times.
- In-memory cache for repeated questions and guardrail checks (exact match); optional semantic cache for rephrased questions (see below).
- Groq client with retries and a fallback model on a second key.
- `/health` and `/ready` endpoints, bearer-token authentication, persistent conversation memory in Postgres (Neon).
- Observability with Logfire across ingestion, guardrails, planning, retrieval, reranking and generation.

**Deployment and engineering**
- Docker image for API and UI, Docker Compose, live deployment on Render and Streamlit Community Cloud.
- Kubernetes manifests (`k8s/`): probes, resource limits, non-root user, HPA; run end to end on a local kind cluster.
- 94 pytest tests with all external services mocked; GitHub Actions runs them and the Docker build on every push.

**Integration and evaluation**
- MCP server (`search_docs`, `ask_docs`, `api_status`), tested in VS Code Copilot Chat. See [DOCS/mcp.md](DOCS/mcp.md).
- Evaluation suite: golden dataset (15 RAG questions, 6 guardrail cases), RAGAS, guardrail precision/recall, noise robustness, German-language check.

**Optional and experimental** (off by default, not yet evaluated)
- Hybrid search (`HYBRID_SEARCH=true`): BM25 keyword search fused with vector search via Reciprocal Rank Fusion.
- Semantic cache (`SEMANTIC_CACHE_ENABLED=true`): a rephrased question reuses an earlier grounded answer,
  skipping search, reranking and the LLM. The key is the planner's English search query, compared by cosine
  similarity (`SEMANTIC_CACHE_THRESHOLD`, default 0.95); German and English answers are cached separately and
  "not covered" replies are never cached. **Measured and kept off:** with Gemini embeddings, rephrasings scored
  0.88–0.93, but "Horizontal Pod Autoscaler" vs. "Vertical Pod Autoscaler" scored 0.93 and "create" vs.
  "delete" a Job 0.84. Any threshold that catches rephrasings would also serve the HPA answer for a VPA
  question, so the cache is not enabled. Details: [DOCS/evaluation.md](DOCS/evaluation.md#semantic-cache).
- Local model (`LLM_PROVIDER=ollama`): all LLM calls on a local Ollama model, so questions never leave the machine.
- NeMo as a second *input* layer (`NEMO_LAYER=true`): its intent detection caught 0 of 3 attacks with gpt-oss,
  which is why the input side uses the LLM classifier and NeMo is used on the output side instead.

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
| Guardrails / privacy | LLM intent classifier (input), NVIDIA NeMo Guardrails self-check rail (output), rule-based PII redaction |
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
├── guardrails/              classifier.py (input), output_rail.py (NeMo output rail), pii.py,
│                            rails.py + colang_rules.py (optional NeMo input layer)
├── ingestion/               loaders, chunker, processor (ingestion CLI)
├── services/cache.py        In-memory cache for repeated questions and guardrail checks
├── services/semantic_cache.py  Optional semantic cache for rephrased questions (off by default)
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
| Answer cache (exact and semantic) | In memory of the API process | At most `CACHE_TTL_SECONDS` (default 1 hour), emptied on every restart |
| Traces | Logfire (EU region), redacted question text and pipeline steps | According to the Logfire project's retention setting |
| Documents | Qdrant Cloud (chunks + embeddings) | Until re-ingested or deleted |

- **Right to erasure (Art. 17):** `DELETE /threads/{thread_id}` removes all stored checkpoints of a conversation.
- **Storage limitation (Art. 5):** conversations whose last message is older than `MEMORY_RETENTION_DAYS` are deleted at API startup.
- **Data minimisation:** personal data in questions is masked before it reaches the LLM, the memory or the logs; answers are masked too.
- **Transparency (EU AI Act):** the chat UI permanently states that answers are AI-generated and can be wrong.
- **Not covered here:** Groq and Gemini are US-based services. For production with personal data you would need data processing agreements (DPAs) with the providers, or EU-hosted or self-hosted models (see `LLM_PROVIDER=ollama`).

---

## Quick start

1. **Requirements:** Python 3.12 and API keys for [Groq](https://console.groq.com/keys),
   [Qdrant Cloud](https://cloud.qdrant.io) and [Google AI Studio](https://aistudio.google.com/apikey)
   ([Logfire](https://logfire.pydantic.dev) optional).
2. **Install:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
   python -m pip install uv
   uv pip install -r requirements.txt
   ```
3. **Configure:** copy `.env.example` to `.env` and add your keys. All settings: [DOCS/configuration.md](DOCS/configuration.md).
4. **Documents and ingestion:** the documents are third-party content and not included. Copy the `DATA`
   folder from the [tutorial repository](https://github.com/d-hackmt/8hr-MARATHON/tree/main/DATA) into the
   project root; to stay within the Gemini free tier, index only the 10 smallest noise PDFs:
   ```powershell
   New-Item -ItemType Directory DATA\noisy_small
   Get-ChildItem DATA\noisy_data\*.pdf | Sort-Object Length | Select-Object -First 10 | Copy-Item -Destination DATA\noisy_small
   python -m app.ingestion.processor DATA/true_data --wipe   # recreates the collection
   python -m app.ingestion.processor DATA/noisy_small        # adds the noise documents
   ```
5. **Run:**
   ```bash
   uvicorn app.main:app --reload --reload-dir app --port 8000   # terminal 1: backend (docs at /docs)
   streamlit run ui/app.py                                       # terminal 2: chat UI
   ```
6. **Tests:** `uv pip install -r requirements-dev.txt` and `pytest` (no API keys needed).

More: [Evaluation](DOCS/evaluation.md) · [Deployment: Docker, Render, Kubernetes, Ollama, Azure mapping](DOCS/deployment.md) · [MCP server](DOCS/mcp.md) · [Architecture diagrams](DOCS/architecture_diagrams.md)

---

## Limitations and next steps

- **The noise set is easy.** Noise documents are far from Kubernetes and each noise PDF is one large chunk;
  close distractors (e.g. Docker Swarm or Nomad docs) would make a stronger test.
- **RAGAS:** 15 questions and an LLM judge, so one sample moves an average by about 0.06. The scored answers
  were collected before the off-topic, language and routing changes of 15–16 Dec 2026; a fresh run is pending.
- **Not yet measured:** hybrid search and the Ollama option.
- **The output rail is off on the free Render instance** (NeMo adds memory and one LLM call per answer); switch it on locally or on Kubernetes with `NEMO_OUTPUT_RAIL=true`.
- **The guardrail classifier fails open** when it cannot produce a label (e.g. Groq's daily limit), so the app stays usable; the relevance threshold still applies.
- **Free tiers** limit the evaluation (small golden set, pacing, two Groq accounts) and the number of users; there is no per-user rate limiting yet.
- **Hosting:** Render's free instance (512 MB RAM) sleeps after 15 minutes; the first request afterwards takes up to a minute.

---

## Credits

Based on the *Build Enterprise-Grade RAG Applications | LIVE 8-Hour Marathon* by Krish Naik's team
