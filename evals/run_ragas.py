"""
RAGAS evaluation from the terminal — robust and resumable.

Why: the Streamlit dashboard keeps results only in the browser session, so a
reconnect or page reload during the ~50-minute run loses everything.
This script saves after every single score and continues where it stopped
(also after a Groq daily-limit stop: just run it again later).

Usage (project root):
    python -m evals.run_ragas           # collect answers if needed, then score
    python -m evals.run_ragas --fresh   # archive the previous run to evals/ragas_runs/, re-collect answers, score again

Step 1 (collecting answers) needs the backend running on localhost:8000.
Scoring uses JUDGE_GROQ (falls back to GROQ_API_KEY).

Files (in evals/):
    pipeline_results.json   answers collected from the live backend
    ragas_progress.json     every score so far (used to resume)
    ragas_summary.json      final averages
"""
import argparse
import asyncio
import json
import math
import os
import sys

from dotenv import load_dotenv

load_dotenv()

import logfire

logfire.configure(service_name="ragas-cli", send_to_logfire="if-token-present", console=False)

from evals import metrics as M
from evals.pipeline import load_golden_dataset, run_pipeline, save_results

HERE = os.path.dirname(os.path.abspath(__file__))
ANSWERS = os.path.join(HERE, "pipeline_results.json")
PROGRESS = os.path.join(HERE, "ragas_progress.json")
SUMMARY = os.path.join(HERE, "ragas_summary.json")


def _load(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _save(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def archive_previous_run():
    """Keep the previous run (e.g. the baseline) for before/after comparison instead of deleting it."""
    from datetime import datetime
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    folder = os.path.join(HERE, "ragas_runs", stamp)
    moved = []
    for path in (ANSWERS, PROGRESS, SUMMARY):
        if os.path.exists(path):
            os.makedirs(folder, exist_ok=True)
            os.replace(path, os.path.join(folder, os.path.basename(path)))
            moved.append(os.path.basename(path))
    if moved:
        print(f"Previous run archived to {folder}: {', '.join(moved)}")


def collect_answers(fresh: bool) -> dict:
    if os.path.exists(ANSWERS) and not fresh:
        print(f"Using saved answers: {ANSWERS}")
        return _load(ANSWERS, None)

    if fresh:
        archive_previous_run()
    print("Step 1: collecting answers from the backend (needs uvicorn on port 8000)...")

    def progress(i, total, question, stage, response=""):
        if stage != "calling":
            status = "ok" if response.strip() else "EMPTY"
            print(f"  [{i + 1}/{total}] {status}: {question[:70]}")

    dataset = run_pipeline(load_golden_dataset(), progress_callback=progress)
    save_results(dataset, ANSWERS)
    print(f"Saved answers to {ANSWERS}")
    return dataset


def metric_specs(llm, emb):
    """(key, metric, function building the RAGAS input from a sample)"""
    return [
        ("faithfulness", M.Faithfulness(llm=llm),
         lambda s: {"user_input": s["question"], "response": s["actual_response"],
                    "retrieved_contexts": s["actual_contexts"]}),
        ("answer_relevancy", M.AnswerRelevancy(llm=llm, embeddings=emb),
         lambda s: {"user_input": s["question"], "response": s["actual_response"]}),
        ("context_precision", M.ContextPrecision(llm=llm),
         lambda s: {"user_input": s["question"], "reference": s["reference"],
                    "retrieved_contexts": s["actual_contexts"]}),
        ("context_recall", M.ContextRecall(llm=llm),
         lambda s: {"user_input": s["question"], "reference": s["reference"],
                    "retrieved_contexts": s["actual_contexts"]}),
        ("answer_correctness", M.AnswerCorrectness(llm=llm, embeddings=emb),
         lambda s: {"user_input": s["question"], "response": s["actual_response"],
                    "reference": s["reference"]}),
    ]


def is_daily_limit(err: Exception) -> bool:
    text = str(err).lower()
    return "per day" in text or "tpd" in text or "rpd" in text


async def score_all(samples: list, progress: dict):
    llm, emb = M._build_judge()
    specs = metric_specs(llm, emb)
    for m_idx, (key, metric, build) in enumerate(specs, 1):
        done = progress.setdefault(key, {})
        todo = [i for i in range(len(samples)) if str(i) not in done]
        if not todo:
            print(f"[{m_idx}/5] {key}: already complete")
            continue
        print(f"[{m_idx}/5] {key}: {len(todo)} samples to score")
        for n, i in enumerate(todo, 1):
            for attempt in range(1, 4):
                try:
                    result = (await metric.abatch_score([build(samples[i])]))[0]
                    value = float(result.value)
                    done[str(i)] = None if math.isnan(value) else round(value, 3)
                    _save(PROGRESS, progress)
                    print(f"    sample {i + 1:>2}: {done[str(i)]}")
                    break
                except Exception as e:
                    if is_daily_limit(e):
                        _save(PROGRESS, progress)
                        print("\nGroq DAILY limit reached. Progress is saved — run this script again later "
                              "(e.g. tomorrow) and it continues from here.")
                        sys.exit(2)
                    print(f"    sample {i + 1:>2}: attempt {attempt} failed "
                          f"({type(e).__name__}: {str(e)[:120]}) — waiting 60 s")
                    await asyncio.sleep(60)
            else:
                print(f"    sample {i + 1:>2}: skipped after 3 attempts (will retry on next run)")
            if n < len(todo):
                await asyncio.sleep(M.COOLDOWN_MINI)  # stay under Groq's per-minute token limit
        if m_idx < len(specs):
            print(f"    cooldown {M.COOLDOWN_STANDARD} s before next metric...")
            await asyncio.sleep(M.COOLDOWN_STANDARD)


def tool_correctness(samples: list) -> float:
    scores = []
    for s in samples:
        called, expected = set(s.get("actual_tools_called") or []), set(s.get("expected_tools") or [])
        union = len(called | expected)
        scores.append(len(called & expected) / union if union else 0.0)
    return sum(scores) / len(scores)


def summarise(samples: list, progress: dict):
    summary = {"judge_context": {"chunks": M.CONTEXT_LIMIT, "chars_per_chunk": M.CONTEXT_TRUNCATE}}
    print("\n================ RAGAS RESULTS ================")
    print(f"judge context: {M.CONTEXT_LIMIT} chunks x up to {M.CONTEXT_TRUNCATE} chars")
    for key in ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]:
        vals = [v for v in progress.get(key, {}).values() if v is not None]
        avg = round(sum(vals) / len(vals), 3) if vals else None
        summary[key] = {"average": avg, "scored": len(vals), "total": len(samples)}
        print(f"{key:<20} {avg if avg is not None else '-':>6}   ({len(vals)}/{len(samples)} scored)")
    tc = round(tool_correctness(samples), 3)
    summary["tool_correctness"] = {"average": tc, "scored": len(samples), "total": len(samples)}
    print(f"{'tool_correctness':<20} {tc:>6}")
    _save(SUMMARY, summary)
    print(f"\nSaved: {SUMMARY}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true", help="re-collect answers and start scoring over")
    args = parser.parse_args()

    dataset = collect_answers(args.fresh)
    samples = M._prep_samples(dataset)
    if not samples:
        sys.exit("No answers found — is the backend running? Try again with --fresh.")
    progress = _load(PROGRESS, {})
    print(f"\nStep 2: scoring {len(samples)} answers with RAGAS (about 75 minutes; safe to stop and resume)\n")
    asyncio.run(score_all(samples, progress))
    summarise(samples, progress)


if __name__ == "__main__":
    main()
