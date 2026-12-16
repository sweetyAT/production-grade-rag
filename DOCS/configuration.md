# Configuration

Back to the [README](../README.md).

## Environment variables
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
| `NEMO_OUTPUT_RAIL` | `true` to check every answer with NeMo's self-check output rail, default `false` |
| `NEMO_LAYER` | `true` to enable NeMo as the second guardrail layer, default `false` |
| `MEMORY_RETENTION_DAYS` | Delete conversations older than this at startup, default `30` (`0` = keep) |
| `LLM_PROVIDER`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `groq` (default) or `ollama` for a local model, default model `qwen2.5:7b` |
| `HYBRID_SEARCH` | `true` = vector + BM25 keyword search fused with Reciprocal Rank Fusion, default `false` |
| `CACHE_ENABLED`, `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES` | In-memory cache for repeated questions, defaults `true`, `3600`, `500` |
| `SEMANTIC_CACHE_ENABLED`, `SEMANTIC_CACHE_THRESHOLD` | Semantic cache: rephrased questions reuse an earlier answer (cosine similarity of the planner's search query). Defaults `false`, `0.95`. Measured on 16 Dec 2026: no threshold separates rephrasings from look-alike questions, so it stays off (see [evaluation.md](evaluation.md#semantic-cache)). Also off when `CACHE_ENABLED=false` |
