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

## RAGAS settings

To stay within Groq's free tier, the judge sees at most 2 retrieved chunks of 300 characters each per
question, and the script pauses between calls (`evals/metrics.py`). Absolute scores, especially
faithfulness, are therefore conservative; compare runs made with the same settings. `run_ragas.py`
saves progress after every sample, stops cleanly when the daily limit is reached and continues on the
next run; `--fresh` archives the previous run to `evals/ragas_runs/`.
