#!/usr/bin/env python3
"""Trace exact-match misses across the three saved full-index development runs."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import missing_support
from posttrain.eval.beir import development, verified_development_runs
from posttrain.eval.metrics import exact_match, normalize_answer
from posttrain.retrieve.snapshot import digest, write_json


def initial_stage(title, initial, final):
    if title in final:
        return "title_present_sentence_missing"
    if title in initial["pool"]:
        return "outside_top_three"
    if title in initial["bm25"] or title in initial["exact"]:
        return "outside_fusion_pool"
    return "absent_from_both_searches"


def answer_mentions(answer, passages):
    """Find whole phrases in each title or body without joining the two fields."""
    words = answer.split()
    if not words:
        return []
    phrase = re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)", re.I)
    return [p["title"] for p in passages if phrase.search(p["title"]) or phrase.search(p["text"])]


def compare_evidence(gold, rows, outcomes, pairs):
    support = {fact["title"] for fact in gold["supporting_facts"]}
    changes = []
    for (i, j), counts in pairs.items():
        left, right = outcomes[i], outcomes[j]
        if left["missing_support_titles"] or right["missing_support_titles"]:
            continue
        counts["complete_in_both"] += 1
        if left["exact"] == right["exact"]:
            if normalize_answer(left["answer"]) != normalize_answer(right["answer"]):
                counts["different_misses"] += 1
            continue
        counts["gains" if right["exact"] else "losses"] += 1
        hit, miss = (i, j) if left["exact"] else (j, i)
        correct = rows[hit]["response"]["passages"]
        missed = rows[miss]["response"]["passages"]
        shared = {(p["title"], p["text"]) for p in correct}
        common = {p["title"] for p in missed if (p["title"], p["text"]) in shared}
        mentions = answer_mentions(outcomes[miss]["answer"], missed)
        changes.append({"exact_run": hit, "miss_run": miss, "miss": outcomes[miss]["answer"],
                        "exact_titles": [p["title"] for p in correct],
                        "miss_titles": [p["title"] for p in missed],
                        "same_support_passages": support <= common,
                        "shared_mentions": [t for t in mentions if t in common],
                        "miss_only_mentions": [t for t in mentions if t not in common]})
    if changes:
        return {"id": gold["id"], "question": gold["question"].strip(), "reference": gold["answer"],
                "support_titles": sorted(support), "comparisons": changes}


def review(dev, initial, runs, previous=()):
    labels = {(m["id"], m["question"].strip(), m["reference"], m["answer"]): m["review"] for m in previous}
    matched = Counter()
    totals, stages, misses = Counter(), Counter(), []
    pairs = {pair: dict(complete_in_both=0, gains=0, losses=0, different_misses=0)
             for pair in combinations(range(len(runs)), 2)}
    switches = []
    for gold, first, *rows in zip(dev, initial, *runs, strict=True):
        question = gold["question"].strip()
        if first["id"] != gold["id"] or first["question"] != question:
            raise ValueError("Initial search does not match the development question")
        outcomes = []
        for row in rows:
            response = row["response"]
            answer = response["answer"]
            em = exact_match(answer, gold["answer"])
            if (row["id"] != gold["id"] or response["question"] != question
                    or row["gold"] != gold["answer"] or row["em"] != em):
                raise ValueError("Saved answer or score does not match the development question")
            docs = {p["title"]: p["text"] for p in response["passages"]}
            missing = sorted({f["title"] for f in missing_support(gold, docs)})
            outcomes.append({"answer": answer, "exact": bool(em), "missing_support_titles": missing})
        switch = compare_evidence(gold, rows, outcomes, pairs)
        if switch:
            switches.append(switch)
        base = outcomes[0]
        totals["questions"] += 1
        if base["exact"]:
            totals["exact_matches"] += 1
            totals["exact_lost_in_any_variant"] += int(any(not o["exact"] for o in outcomes[1:]))
            continue
        response = rows[0]["response"]
        final = {p["title"]: p["text"] for p in response["passages"]}
        gaps = {t: initial_stage(t, first, final) for t in base["missing_support_titles"]}
        stages.update(gaps.values())
        recovered = any(o["exact"] for o in outcomes[1:])
        same = len({normalize_answer(o["answer"]) for o in outcomes}) == 1
        complete = all(not o["missing_support_titles"] for o in outcomes)
        totals["misses"] += 1
        totals["misses_with_complete_support"] += int(not gaps)
        totals["misses_with_incomplete_support"] += int(bool(gaps))
        totals["incomplete_without_followup"] += int(bool(gaps) and not response["search_queries"])
        totals["exact_in_any_variant"] += int(recovered)
        totals["incomplete_exact_in_any_variant"] += int(bool(gaps) and recovered)
        totals["same_miss_with_complete_support_in_all_runs"] += int(same and complete)
        label = labels.get((gold["id"], question, gold["answer"], base["answer"]))
        if same and complete:
            matched[label or "no_matching_review"] += 1
        misses.append({"id": gold["id"], "question": question, "reference": gold["answer"],
                       "initial_stage_by_missing_title": gaps, "followups": response["search_queries"],
                       "same_normalized_answer": same, "previous_review": label, "outcomes": outcomes})
    return {"complete_evidence": {"pairs": [{"runs": list(pair), **counts} for pair, counts in pairs.items()],
                                  "questions_switching_exact_match": len(switches), "switches": switches},
            "totals": dict(totals), "initial_stage_counts_by_question_and_title": dict(stages),
            "previous_review_of_same_miss_with_complete_support": dict(matched), "misses": misses}


def main():
    reports, records = verified_development_runs(ROOT)
    default = reports[0]
    initial = json.loads((ROOT / "data/indexes/beir_hotpot_v1/development/initial.json").read_bytes())["rows"]
    if digest(initial) != default["identity"]["initial_sha256"]:
        raise ValueError("Initial search results changed")
    previous = json.loads((ROOT / "artifacts/generation_development_review.json").read_bytes())
    if previous["dev_sha256"] != default["dev_sha256"]:
        raise ValueError("Manual review uses a different development split")
    result = review(development(ROOT), initial, [r["results"] for r in reports], previous["misses"])
    evidence = result.pop("complete_evidence")
    write_json(ROOT / "artifacts/beir_answer_switches.json", {
        "scope": "Pairs with all annotated sentences in both runs. Run indices start at zero. "
                 "Mentions are phrase matches in saved titles or bodies, not evidence of copying.",
        "runs": records, **evidence})
    print(json.dumps({k: v for k, v in evidence.items() if k != "switches"}, indent=2))
    write_json(ROOT / "artifacts/beir_generation_misses.json", {
        "scope": "Default development misses. Outcomes follow run order. Stages describe only the initial search.",
        "runs": records, "previous_review_sha256": digest(previous), **result})
    print(json.dumps({k: v for k, v in result.items() if k != "misses"}, indent=2))


if __name__ == "__main__":
    main()
