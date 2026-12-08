"""Compare retrieval quality on a fixed fictional corpus and optionally score answers."""
import argparse
import json
from pathlib import Path
from statistics import median
import re
from time import perf_counter
from uuid import uuid4

import httpx

HERE = Path(__file__).parent


def evaluate(api: str, answers: bool, suite: str = "development") -> dict:
    fixture = HERE if suite == "development" else HERE / suite
    documents = json.loads((fixture / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((fixture / "questions.json").read_text(encoding="utf-8"))
    collection = "eval-" + uuid4().hex
    with httpx.Client(base_url=api, timeout=180, trust_env=False) as client:
        def post(path, payload):
            reply = client.post(path, json={"collection": collection, **payload})
            reply.raise_for_status()
            return reply.json()

        models = client.get("/health").raise_for_status().json()
        for document in documents:
            post("/documents", document)
        modes = {}
        labeled = [row for row in questions if "title" in row]
        for mode in ("keyword", "vector", "hybrid"):
            ranks, timings = [], []
            for row in labeled:
                start = perf_counter()
                found = post("/search", {"mode": mode, "question": row["question"], "k": 5})["results"]
                timings.append(1000 * (perf_counter() - start))
                rank = next((i for i, hit in enumerate(found, 1) if hit["title"] == row["title"]), None)
                ranks.append(rank)
            modes[mode] = {
                "recall_at_1": round(sum(rank == 1 for rank in ranks) / len(ranks), 4),
                "recall_at_5": round(sum(rank is not None for rank in ranks) / len(ranks), 4),
                "mrr_at_5": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 4),
                "median_query_ms": round(median(timings), 1),
                "gold_source_ranks": ranks,
            }
        report = {"suite": suite, "documents": len(documents), "labeled_questions": len(labeled), "models": models,
                  "retrieval": modes}
        if answers:
            cases = []
            for row in questions:
                start = perf_counter()
                answer = post("/ask", {"question": row["question"], "mode": "hybrid", "k": 4})
                elapsed_ms = (perf_counter() - start) * 1000
                titles = [claim["citation"]["title"] for claim in answer["claims"]]
                fact = row.get("fact")
                if fact:
                    expected_fact = re.compile(r"(?<!\w)" + re.escape(fact) + r"(?!\w)", re.IGNORECASE)
                    correct = any(expected_fact.search(claim["statement"])
                                  and claim["citation"]["title"] == row["title"]
                                  for claim in answer["claims"])
                else:
                    correct = answer["abstained"]
                cases.append({"question": row["question"], "gold_title": row.get("title"), "gold_fact": fact,
                              "verified_by_fixture": correct, "abstained": answer["abstained"],
                              "evidence_similarity": answer.get("evidence_similarity"),
                              "latency_ms": round(elapsed_ms, 1),
                              "citation_titles": titles, "answer": answer["answer"], "claims": answer["claims"]})
            report["answers"] = {
                "correct_fact_and_source": sum(c["verified_by_fixture"] for c in cases if c["gold_title"]),
                "answerable_questions": len(labeled),
                "correct_abstentions": sum(c["verified_by_fixture"] for c in cases if not c["gold_title"]),
                "unanswerable_questions": len(questions) - len(labeled),
                "total_citations": sum(len(case["claims"]) for case in cases),
                "median_answer_ms": round(median(case["latency_ms"] for case in cases), 1),
                "cases": cases,
            }
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--suite", choices=("development", "holdout", "confirmation", "coverage"), default="development")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    result = json.dumps(evaluate(options.api, options.answers, options.suite), indent=2) + "\n"
    print(result)
    if options.output:
        options.output.write_text(result)
