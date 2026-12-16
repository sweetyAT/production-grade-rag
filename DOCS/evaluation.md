# Evaluation

Back to the [README](../README.md).

| Evaluation | What it measures | Script |
|---|---|---|
| Live pipeline | Each of the 15 golden questions gets an answer from the running API | `evals/app.py`, `evals/pipeline.py` |
| Guardrails (input) | Precision/recall on 3 attacks + 3 legitimate questions | `evals/guardrails_eval.py` |
| Output rail (NeMo) | Blocks 4 unsafe answers, passes 4 normal technical answers | `evals/output_rail_eval.py` |
| RAGAS | Faithfulness, answer relevancy, context precision/recall, answer correctness (LLM judge on a separate key) | `evals/run_ragas.py` |
| Noise robustness | Share of noise chunks in the retrieved context; score separation for unanswerable questions | `evals/noise_eval.py` |
| German questions | German versions of five golden questions vs. the English originals | `evals/german_eval.py` |
| Semantic cache | Cosine similarity of rephrased vs. look-alike search queries, to choose a cache threshold | `evals/semantic_cache_eval.py` |

## Run the evaluations
```bash
# Windows: set UTF-8 mode first
#   $env:PYTHONUTF8 = "1"
streamlit run evals/app.py --server.fileWatcherType none   # dashboard: live pipeline -> guardrails -> RAGAS
python -m evals.noise_eval                                 # noise robustness + threshold check
python -m evals.run_ragas                                  # resumable RAGAS run (CLI)
python -m evals.german_eval                                # German questions vs. English originals
python -m evals.output_rail_eval                           # NeMo output rail on 8 hand-written answers
```
The RAGAS step scores one sample at a time with pauses to stay within Groq's free-tier
limits and takes about 50 minutes. The backend must be running for the live pipeline and guardrail tests.

## Relevance threshold

**How the relevance threshold was chosen** (`evals/noise_eval.py`): for the 15 answerable questions
the best FlashRank score was between 0.885 and 0.999; for 4 unanswerable questions it was at most
0.182. A threshold of 0.5 separates both groups. For the question about NVIDIA GPUs, 3 of the 5
retrieved chunks came from noise documents, which is exactly the case the threshold now catches.

## RAGAS

Clean run: answers collected from the live pipeline on 13 Dec 2026 (new conversation per question), scored on
14–16 Dec with `gpt-oss-20b` as judge. The judge first saw only 2 chunks × 300 characters, then the same
context the responder used (5 chunks × up to 1,500 characters).

| Metric | Judge sees 2 × 300 characters | Judge sees 5 × up to 1,500 characters |
|---|---|---|
| Faithfulness | 0.19 | **0.88** |
| Answer relevancy | 0.69 | **0.78** |
| Context precision | 0.37 | **0.70** |
| Context recall | 0.22 | **0.84** |
| Answer correctness | 0.57 | **0.61** |
| Tool correctness | 0.87 | **0.93** (14/15 retrieved) |

The truncated judge could not find most claims in 600 characters and marked them as unsupported, so the
left column measures the cut, not the pipeline. The first collection also hit a production bug: a NUL
character in the planner output made the Postgres checkpointer fail ("internal error"); text is now cleaned
before it enters the graph state.

Per-sample findings (right column):
- **Sample 3, routing:** "How do you fill the Redis work queue with tasks using the CLI?" was routed as
  conversational and answered from the model's own knowledge (faithfulness 0). The conversational prompt now
  refuses such questions, and the planner prompt now sends technical how-to questions to search.
- **Sample 2, retrieval:** the `job-wq-2` / parallelism question retrieved related but wrong chunks
  (context recall 0); the answer said the documentation covers it only briefly. Exact names are the case
  hybrid BM25 search targets (not yet measured).
- **Answer correctness:** short, correct answers such as `databricks jobs get <job-id>` (0.38) or
  `batch/v1` (0.39) score low against longer reference answers.

With 15 questions one sample moves an average by about 0.06, so compare runs only for large differences.

### First RAGAS runs (invalid)

Two RAGAS runs (answers collected on 30 Nov and 2 Dec 2026) turned out not to measure the RAG pipeline:

- **Shared conversation memory across runs.** `evals/pipeline.py` sent question *i* with the thread id
  `eval_run_i` in every run. Conversation memory is stored in Postgres and survives restarts, so the planner saw
  the same question in the history and answered it from memory without retrieval: 10 of 15 questions in the
  first run and 8 of 15 in the second.
- **Reference contexts substituted.** When an answer had no retrieved context, `evals/metrics.py` used the
  golden reference contexts instead, which made those answers look grounded and inflated context precision
  and recall.
- **Truncated judge context** (2 × 300 characters, for Groq's free tier) makes faithfulness too strict.

| Metric | Run 1 (30 Nov) | Run 2 (2 Dec) |
|---|---|---|
| Faithfulness | 0.33 | 0.26 |
| Answer relevancy | 0.70 | 0.65 |
| Context precision | 0.93 | 0.67 |
| Context recall | 0.74 | 0.54 |
| Answer correctness | 0.40 | 0.56 |

Kept for transparency only; these numbers are not comparable and not used as results. Fixes: a new thread id
per question and run (`eval_<timestamp>_<i>`), and no substitution of reference contexts. The clean run is
reported above.

## Semantic cache

`python -m evals.semantic_cache_eval` (16 Dec 2026) embeds 12 pairs of planner-style search queries with
the production model (Gemini `gemini-embedding-2-preview`) and prints their cosine similarity.

| Pair | Kind | Similarity |
|---|---|---|
| install Metrics Server for Kubernetes autoscaling / how to install the Kubernetes Metrics Server | same | 0.932 |
| start a local Kubernetes cluster with Minikube / how to start Minikube local cluster | same | 0.925 |
| difference between HPA and VPA in Kubernetes / Kubernetes HPA vs VPA comparison | same | 0.915 |
| Kubernetes Job valid restart policy values / allowed restartPolicy values for a Kubernetes Job pod | same | 0.908 |
| Databricks CLI command to get job details / retrieve a specific Databricks job with the CLI | same | 0.905 |
| how do Kubernetes CronJobs work / Kubernetes CronJob explanation | same | 0.877 |
| Kubernetes Horizontal Pod Autoscaler / Kubernetes Vertical Pod Autoscaler | different | **0.934** |
| Databricks CLI get job details / Databricks REST API get job details | different | 0.897 |
| Kubernetes Job parallelism field / Kubernetes Job completions field | different | 0.883 |
| create a Kubernetes Job / delete a Kubernetes Job | different | 0.839 |
| start Redis for a Kubernetes work queue / fill the Redis work queue with tasks | different | 0.762 |
| Kubernetes Job restart policy / Kubernetes CronJob schedule syntax | different | 0.756 |

There is no clean separation: the highest look-alike pair (0.934) scores above every rephrasing (≤ 0.932).
A threshold low enough to catch rephrasings would serve the HPA answer for a VPA question; at the default
0.95 no rephrasing hits. In technical documentation one word changes the answer, and single-query
embeddings do not capture that reliably, so the semantic cache stays off (`SEMANTIC_CACHE_ENABLED=false`).
The exact-match cache stays on. A possible next step is to accept a hit only if the new question also
retrieves the same top chunks as the cached one; that saves the LLM call but not the search, and would
need its own measurement. 12 pairs are a small sample, but one counterexample is enough to show the risk.

## Latency and cost (15 golden questions, 2 Dec 2026)

Server-side latency from `GET /stats` after a fresh API start: p50 3.3 s, p95 11.5 s, average 4.1 s.
Average per stage: responder 2.5 s, search (Gemini embedding + Qdrant) 1.3 s, planner 0.6 s,
guardrail classifier 0.4 s, reranking 0.09 s. 44 LLM calls and 60,044 tokens in total, about $0.012 at
Groq's list prices (< $0.001 per question). LLM calls make up most of the time; retrieval is fast.

## RAGAS settings

The judge sees the same context as the responder: up to 5 chunks of up to 1,500 characters
(`RAGAS_CONTEXT_LIMIT`, `RAGAS_CONTEXT_CHARS` in `.env` lower this if Groq rejects requests as too large).
The script pauses 60 s between samples (`evals/metrics.py`); a full run takes about 75 minutes and, on Groq's
free tier, usually more than one day's token budget. The judge uses `JUDGE_GROQ`, so evaluation does not use
the live app's key. Compare runs only when they use the same settings. `run_ragas.py`
saves progress after every sample, stops cleanly when the daily limit is reached and continues on the
next run; `--fresh` archives the previous run to `evals/ragas_runs/`.
