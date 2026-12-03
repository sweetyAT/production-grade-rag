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

## First RAGAS runs (invalid)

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
per question and run (`eval_<timestamp>_<i>`), and no substitution of reference contexts. A clean run is pending.

## Latency and cost (15 golden questions, 2 Dec 2026)

Server-side latency from `GET /stats` after a fresh API start: p50 3.3 s, p95 11.5 s, average 4.1 s.
Average per stage: responder 2.5 s, search (Gemini embedding + Qdrant) 1.3 s, planner 0.6 s,
guardrail classifier 0.4 s, reranking 0.09 s. 44 LLM calls and 60,044 tokens in total, about $0.012 at
Groq's list prices (< $0.001 per question). LLM calls make up most of the time; retrieval is fast.

## RAGAS settings

To stay within Groq's free tier, the judge sees at most 2 retrieved chunks of 300 characters each per
question, and the script pauses between calls (`evals/metrics.py`). Absolute scores, especially
faithfulness, are therefore conservative; compare runs made with the same settings. `run_ragas.py`
saves progress after every sample, stops cleanly when the daily limit is reached and continues on the
next run; `--fresh` archives the previous run to `evals/ragas_runs/`.
