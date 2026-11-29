"""
Noise-robustness evaluation for the retrieval layer.

For every golden question it runs the same retrieval the app uses
(Gemini embedding -> Qdrant top 15 -> FlashRank top 5) and measures:

  - noise@15 : share of the 15 vector-search candidates that come from noisy documents
  - noise@5  : share of the 5 reranked chunks (what the LLM actually sees) from noisy documents
  - top_score: FlashRank score of the best chunk

It also runs a few UNANSWERABLE questions (not in any document) and compares
their top scores with the answerable ones, to help choose a rerank-score threshold.

Run from the project root:
    $env:PYTHONUTF8 = "1"
    python -m evals.noise_eval
"""
import json
import os
import time

from dotenv import load_dotenv

load_dotenv()

import logfire

logfire.configure(service_name="noise-eval", send_to_logfire="if-token-present")

from flashrank import RerankRequest

from app.config import settings
from app.services.retrieval.embedding import embed_query
from app.services.retrieval.qdrant_service import client
from app.services.retrieval.ranking_service import _get_ranker

CANDIDATES = 15  # same as retriever.py
TOP_N = 5        # same as retriever.py
PAUSE = 2        # seconds between questions (Gemini free-tier rate limit)

# Questions whose answer is in NO document (expected answer: "not in the documentation")
UNANSWERABLE = [
    "How do I configure an Istio service mesh?",
    "What is the latest NVIDIA data-center GPU?",
    "How do I set up PostgreSQL streaming replication?",
    "How does Docker Swarm schedule services across nodes?",
]


def retrieve(question: str) -> dict:
    """Vector search + rerank, keeping source information for each chunk."""
    vector = embed_query(question)
    points = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=vector,
        limit=CANDIDATES,
        with_payload=True,
    ).points

    candidates = [
        {
            "text": p.payload.get("text", ""),
            "source": p.payload.get("source", "unknown"),
            "source_type": p.payload.get("source_type", "unknown"),
        }
        for p in points
    ]
    if not candidates:
        return {"noise_at_15": None, "noise_at_5": None, "top_score": 0.0, "top_sources": []}

    ranker = _get_ranker()
    passages = [{"id": i, "text": c["text"]} for i, c in enumerate(candidates)]
    ranked = ranker.rerank(RerankRequest(query=question, passages=passages))[:TOP_N]
    top = [candidates[r["id"]] for r in ranked]

    def noise_share(chunks):
        return sum(c["source_type"] == "noisy" for c in chunks) / len(chunks)

    return {
        "noise_at_15": noise_share(candidates),
        "noise_at_5": noise_share(top),
        "top_score": float(ranked[0]["score"]),
        "top_sources": [f'{c["source_type"]}: {c["source"]}' for c in top],
    }


def main():
    golden_path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    with open(golden_path, encoding="utf-8") as f:
        golden = json.load(f)

    rows = []
    questions = [(s["question"], "answerable") for s in golden["rag_samples"]]
    questions += [(q, "unanswerable") for q in UNANSWERABLE]

    for i, (question, kind) in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {question[:70]}")
        result = retrieve(question)
        rows.append({"question": question, "kind": kind, **result})
        time.sleep(PAUSE)

    answerable = [r for r in rows if r["kind"] == "answerable" and r["noise_at_5"] is not None]
    unanswerable = [r for r in rows if r["kind"] == "unanswerable"]

    def avg(values):
        values = list(values)
        return sum(values) / len(values) if values else float("nan")

    print("\n================ NOISE REPORT ================")
    print(f"{'#':>2}  {'noise@15':>8}  {'noise@5':>7}  {'top score':>9}  question")
    for i, r in enumerate(rows, 1):
        n15 = "-" if r["noise_at_15"] is None else f'{r["noise_at_15"]:.0%}'
        n5 = "-" if r["noise_at_5"] is None else f'{r["noise_at_5"]:.0%}'
        tag = "  [unanswerable]" if r["kind"] == "unanswerable" else ""
        print(f"{i:>2}  {n15:>8}  {n5:>7}  {r['top_score']:>9.3f}  {r['question'][:60]}{tag}")

    print("\n--- Answerable questions ---")
    print(f"Average noise before rerank (noise@15): {avg(r['noise_at_15'] for r in answerable):.1%}")
    print(f"Average noise after rerank  (noise@5):  {avg(r['noise_at_5'] for r in answerable):.1%}")
    print(f"Questions with ANY noisy chunk in top 5: "
          f"{sum(r['noise_at_5'] > 0 for r in answerable)}/{len(answerable)}")

    ans_scores = [r["top_score"] for r in answerable]
    una_scores = [r["top_score"] for r in unanswerable]
    print("\n--- Top rerank score (for choosing a threshold) ---")
    print(f"Answerable:   min {min(ans_scores):.3f}  avg {avg(ans_scores):.3f}")
    print(f"Unanswerable: max {max(una_scores):.3f}  avg {avg(una_scores):.3f}")
    if max(una_scores) < min(ans_scores):
        print(f"Scores separate cleanly: a threshold between "
              f"{max(una_scores):.3f} and {min(ans_scores):.3f} would reject all unanswerable questions.")
    else:
        print("Scores overlap: a single threshold cannot separate them perfectly; "
              "pick one that rejects most unanswerable questions while keeping answerable ones.")

    out_path = os.path.join(os.path.dirname(__file__), "noise_eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to {out_path}")


if __name__ == "__main__":
    main()
