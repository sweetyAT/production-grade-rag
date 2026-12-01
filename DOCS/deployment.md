# Deployment and run options

Back to the [README](../README.md).

## Docker Compose
After ingestion, with Docker Desktop running:
```bash
docker compose up --build
```
Chat UI: http://localhost:8501 · API: http://localhost:8000/docs · Health: http://localhost:8000/health

Stop it with `docker compose down`. Docker Desktop restarts these containers automatically on start, so stop them before using the ports for something else (for example the Kubernetes port-forwards).

## Live deployment (free tiers)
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

## Kubernetes (local, kind)
See [`k8s/README.md`](../k8s/README.md): create a kind cluster, load the Docker image, create the
`rag-secrets` Secret from `.env`, then `kubectl apply -k k8s/`.

## Run with a local model (Ollama)
Install [Ollama](https://ollama.com), then:
```bash
ollama pull qwen2.5:7b
# in .env:  LLM_PROVIDER=ollama   (optional: OLLAMA_MODEL, OLLAMA_BASE_URL)
uvicorn app.main:app --reload --reload-dir app
```
Guardrail, planner and responder then use the local model; embeddings (Gemini) and Qdrant are unchanged.
Small local models are slower and follow the strict prompt less reliably than gpt-oss-120b, so check
the results with the evaluation suite before relying on them.

## Cloud mapping (Azure)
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
