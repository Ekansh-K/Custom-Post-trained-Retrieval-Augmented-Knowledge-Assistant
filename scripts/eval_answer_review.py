#!/usr/bin/env python3
"""Score evidence-based answer candidates without changing any stored model response."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import missing_support
from posttrain.eval.answer_review import propose
from posttrain.eval.beir import development, verified_generation
from posttrain.eval.metrics import exact_match, paired_disagreement, token_f1
from posttrain.retrieve.snapshot import write_json


def compare(dev, rows):
    changes, original, trial = [], [], []
    raw_f1 = candidate_f1 = 0.0
    complete = 0
    for gold, row in zip(dev, rows, strict=True):
        response = row["response"]
        question, answer, docs = response["question"], response["answer"], response["passages"]
        candidate = propose(question, answer, docs)
        reference = gold["answer"]
        before = exact_match(answer, reference)
        if (gold["id"] != row["id"] or gold["question"].strip() != question
                or reference != row["gold"] or row["em"] != before):
            raise ValueError("Saved answer or score differs from development record")
        covered = not missing_support(gold, {p["title"]: p["text"] for p in docs})
        complete += int(covered)
        value = candidate["answer"] if candidate else answer
        original.append(before)
        trial.append(exact_match(value, reference))
        raw_f1 += token_f1(answer, reference)
        candidate_f1 += token_f1(value, reference)
        if candidate:
            changes.append({"id": row["id"], "question": question, "model_answer": answer,
                            "candidate": candidate, "reference": reference, "complete_support": covered,
                            "exact_before": before, "exact_after": trial[-1]})
    return {"questions": len(rows), "complete_support": complete,
            "exact_before": sum(original), "exact_after": sum(trial),
            "mean_f1_before": raw_f1 / len(rows), "mean_f1_after": candidate_f1 / len(rows),
            "paired": paired_disagreement(original, trial), "changes": changes}


def main():
    dev = development(ROOT)
    results = []
    for width, count in ((20, 3), (40, 3), (40, 5)):
        run, check = verified_generation(ROOT, width, count)
        review = compare(dev, run["results"])
        if (review["exact_before"] != check["metrics"]["exact_matches"]
                or review["complete_support"] != check["support_sentence_coverage"]["final_support"]):
            raise ValueError("Baseline score or evidence coverage changed")
        results.append({"rerank_candidates": width, "passages_per_search": count,
                        "report_sha256": check["report_sha256"], **review})
        print(width, count, json.dumps({k: v for k, v in review.items() if k != "changes"}))
    write_json(ROOT / "artifacts/beir_answer_review.json", {
        "scope": "Offline postprocessing on the same reconstructed development questions in three saved runs. "
                 "Rules were developed after reviewing this split. No new generation or reserved test.",
        "runs": results})


if __name__ == "__main__":
    main()
