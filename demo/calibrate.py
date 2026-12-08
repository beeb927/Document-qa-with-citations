"""Select a similarity cutoff using only the development benchmark."""
import argparse
import json
from fractions import Fraction
from pathlib import Path


def choose_cutoff(report: dict) -> list[dict]:
    if (report.get("suite") != "development"
            or report["models"].get("answer_strategy") != "ranked"
            or report["models"].get("min_evidence_similarity") != -1):
        raise ValueError("Expected an ungated ranked development report")
    cases = report["answers"]["cases"]
    supported = [case for case in cases if case["gold_title"]]
    unsupported = [case for case in cases if not case["gold_title"]]
    if not supported or not unsupported:
        raise ValueError("Calibration requires both supported and unsupported questions")

    def accepted(case: dict, cutoff: float) -> bool:
        similarity = case["evidence_similarity"]
        return similarity is not None and similarity >= cutoff

    rows = []
    for points in range(35, 76, 5):
        cutoff = points / 100
        correct = sum(case["verified_by_fixture"] and accepted(case, cutoff) for case in supported)
        abstained = sum(not accepted(case, cutoff) for case in unsupported)
        balanced = (Fraction(correct, len(supported)) + Fraction(abstained, len(unsupported))) / 2
        rows.append((balanced, correct, cutoff, abstained))
    return [
        {"cutoff": cutoff, "correct_fact_and_source": correct, "correct_abstentions": abstained,
         "balanced_score": round(float(balanced), 4)}
        for balanced, correct, cutoff, abstained in sorted(rows, reverse=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    options = parser.parse_args()
    report = json.loads(options.report.read_text(encoding="utf-8"))
    print(json.dumps(choose_cutoff(report), indent=2))
