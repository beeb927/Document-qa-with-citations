"""Compare two saved answer benchmarks for the same fixture question by question."""
import argparse
import json
from pathlib import Path


def compare(before: dict, after: dict) -> dict:
    if before["suite"] != after["suite"]:
        raise ValueError("Benchmark reports must use the same suite")

    def read_cases(report):
        rows = report["answers"]["cases"]
        cases = {(row["question"], row["gold_title"], row["gold_fact"]): row for row in rows}
        if len(cases) != len(rows):
            raise ValueError("Benchmark contains duplicate cases")
        return cases

    original, candidate = read_cases(before), read_cases(after)
    if original.keys() != candidate.keys():
        raise ValueError("Benchmark questions or expected answers differ")

    recovered, regressed = [], []
    union_correct = 0
    for identity, previous in original.items():
        current = candidate[identity]
        if current["verified_by_fixture"] and not previous["verified_by_fixture"]:
            recovered.append(identity[0])
        if previous["verified_by_fixture"] and not current["verified_by_fixture"]:
            regressed.append(identity[0])
        # Replay a policy that tries the candidate only when the original abstains.
        chosen = current if previous["abstained"] else previous
        union_correct += chosen["verified_by_fixture"]

    return {
        "suite": before["suite"],
        "recovered": recovered,
        "regressed": regressed,
        "correct_with_candidate_only_after_original_abstains": union_correct,
        "question_count": len(original),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(*(json.loads(path.read_text(encoding="utf-8"))
                               for path in (args.before, args.after))), indent=2))
