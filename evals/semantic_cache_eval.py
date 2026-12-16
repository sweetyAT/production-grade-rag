"""
Semantic cache threshold check.

Embeds pairs of planner-style search queries with the production embedding model and prints
their cosine similarity. "same" pairs ask the same thing in different words and should be
cache hits; "different" pairs share words but ask something else and must NOT be hits.
A safe threshold lies above every "different" pair and, ideally, below every "same" pair.

Usage (project root, needs GEMINI_API_KEY in .env):
    python -m evals.semantic_cache_eval
Writes evals/semantic_cache_eval_results.json.
"""
import json
import os

from dotenv import load_dotenv

load_dotenv()

import numpy as np  # noqa: E402

from app.services.retrieval.embedding import embed_query  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "semantic_cache_eval_results.json")

PAIRS = [
    # same meaning, different wording -> should be a hit
    ("same", "how do Kubernetes CronJobs work", "Kubernetes CronJob explanation"),
    ("same", "Kubernetes Job valid restart policy values", "allowed restartPolicy values for a Kubernetes Job pod"),
    ("same", "start a local Kubernetes cluster with Minikube", "how to start Minikube local cluster"),
    ("same", "Databricks CLI command to get job details", "retrieve a specific Databricks job with the CLI"),
    ("same", "difference between HPA and VPA in Kubernetes", "Kubernetes HPA vs VPA comparison"),
    ("same", "install Metrics Server for Kubernetes autoscaling", "how to install the Kubernetes Metrics Server"),
    # similar words, different meaning -> must NOT be a hit
    ("different", "create a Kubernetes Job", "delete a Kubernetes Job"),
    ("different", "Kubernetes Job restart policy", "Kubernetes CronJob schedule syntax"),
    ("different", "Kubernetes Horizontal Pod Autoscaler", "Kubernetes Vertical Pod Autoscaler"),
    ("different", "Databricks CLI get job details", "Databricks REST API get job details"),
    ("different", "start Redis for a Kubernetes work queue", "fill the Redis work queue with tasks"),
    ("different", "Kubernetes Job parallelism field", "Kubernetes Job completions field"),
]


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    rows = []
    for kind, a, b in PAIRS:
        sim = cosine(embed_query(a), embed_query(b))
        rows.append({"kind": kind, "a": a, "b": b, "similarity": round(sim, 4)})
        print(f"{kind:<10} {sim:.3f}  {a}  |  {b}")

    same = [r["similarity"] for r in rows if r["kind"] == "same"]
    different = [r["similarity"] for r in rows if r["kind"] == "different"]
    lowest_same, highest_different = min(same), max(different)
    print(f"\nlowest 'same' pair:       {lowest_same:.3f}")
    print(f"highest 'different' pair: {highest_different:.3f}")
    if highest_different < lowest_same:
        print(f"Clean separation: any threshold between {highest_different:.3f} and {lowest_same:.3f} "
              "keeps every 'different' pair out.")
    else:
        print("No clean separation: set the threshold above the highest 'different' pair "
              f"({highest_different:.3f}); some rephrasings will then miss the cache, which is the safe side.")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"pairs": rows, "lowest_same": lowest_same, "highest_different": highest_different},
                  f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
