"""
German-language check: do German questions get the same retrieval as the English originals,
and a German answer?

For each question in evals/golden_dataset_de.json it calls the running API:
  1. POST /search with the ENGLISH original     -> top source + rerank score (baseline)
  2. POST /search with the GERMAN question      -> raw retrieval without translation
  3. POST /query  with the GERMAN question      -> full pipeline: the planner writes an English
                                                   search query, the responder answers in German
Unanswerable German questions should end with the relevance check failing.

/search makes no LLM call; /query uses about 3 Groq calls per question (pause between questions).

Run from the project root with the backend running:
    $env:PYTHONUTF8 = "1"
    python -m evals.german_eval
Results: evals/german_results.json
"""
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

API = os.getenv("RAG_API_URL", os.getenv("BACKEND_URL", "http://127.0.0.1:8000")).rstrip("/")
HEADERS = {"Authorization": f"Bearer {os.getenv('RAG_API_KEY')}"} if os.getenv("RAG_API_KEY") else {}
PAUSE_BETWEEN_QUERIES = 20  # seconds, Groq free tier
HERE = os.path.dirname(__file__)


def _search(q: str) -> dict:
    r = requests.post(f"{API}/search", json={"q": q, "top_k": 5}, headers=HEADERS, timeout=120)
    r.raise_for_status()
    data = r.json()
    top = data["results"][0] if data["results"] else {}
    return {"top_source": top.get("source"), "top_score": data.get("top_score"), "relevant": data.get("relevant")}


def _query(q: str, thread_id: str) -> dict:
    r = requests.post(f"{API}/query", json={"q": q, "thread_id": thread_id}, headers=HEADERS, timeout=150)
    r.raise_for_status()
    data = r.json()
    steps = data.get("thought_process") or []
    search_term = next((s.split(":", 1)[1].strip() for s in steps if s.startswith("Search Term:")), None)
    # Refused = relevance check failed (not in the documents) OR the input guardrail blocked it (off topic)
    not_found = any(s.startswith("Relevance check: failed") or s.startswith("LLM: Skipped")
                    or s.startswith("Intent: Guardrails Fired") for s in steps)
    return {"answer": data.get("answer"), "search_term": search_term, "not_found": not_found, "steps": steps}


def main():
    with open(os.path.join(HERE, "golden_dataset_de.json"), encoding="utf-8") as f:
        de = json.load(f)
    with open(os.path.join(HERE, "golden_dataset.json"), encoding="utf-8") as f:
        english = {s["id"]: s["question"] for s in json.load(f)["rag_samples"]}

    rows = []
    run = int(time.time())
    for item in de["questions"]:
        q_en, q_de = english[item["id"]], item["question_de"]
        print(f"\n[{item['id']}] {q_de}")
        en, de_raw = _search(q_en), _search(q_de)
        full = _query(q_de, thread_id=f"german-eval-{run}-{item['id']}")
        row = {"id": item["id"], "question_en": q_en, "question_de": q_de,
               "search_en": en, "search_de_raw": de_raw, "query_de": full}
        print(f"   EN /search : {en['top_source']}  score {en['top_score']}")
        print(f"   DE /search : {de_raw['top_source']}  score {de_raw['top_score']}  (no translation)")
        print(f"   DE /query  : search term -> {full['search_term']!r}, not_found={full['not_found']}")
        print(f"   answer     : {(full['answer'] or '')[:160]!r}")
        rows.append(row)
        time.sleep(PAUSE_BETWEEN_QUERIES)

    for item in de["unanswerable"]:
        q_de = item["question_de"]
        print(f"\n[unanswerable] {q_de}")
        full = _query(q_de, thread_id=f"german-eval-{run}-unanswerable")
        print(f"   DE /query  : not_found={full['not_found']}  answer {(full['answer'] or '')[:120]!r}")
        rows.append({"question_de": q_de, "unanswerable": True, "query_de": full})
        time.sleep(PAUSE_BETWEEN_QUERIES)

    answerable = [r for r in rows if not r.get("unanswerable")]
    summary = {
        "answerable": len(answerable),
        "answered_de": sum(1 for r in answerable if not r["query_de"]["not_found"]),
        "raw_de_search_relevant": sum(1 for r in answerable if r["search_de_raw"]["relevant"]),
        "en_search_relevant": sum(1 for r in answerable if r["search_en"]["relevant"]),
        "unanswerable_refused": sum(1 for r in rows if r.get("unanswerable") and r["query_de"]["not_found"]),
        "unanswerable": sum(1 for r in rows if r.get("unanswerable")),
    }
    print("\nSUMMARY", json.dumps(summary, indent=2))
    with open(os.path.join(HERE, "german_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2, ensure_ascii=False)
    print("Saved evals/german_results.json")


if __name__ == "__main__":
    main()
