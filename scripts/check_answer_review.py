#!/usr/bin/env python3
"""Stress-test the frozen answer rules on disjoint public training questions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.hotpot_migration import DATASET_REVISION, TRAIN_FILES
from posttrain.eval.answer_review import propose
from posttrain.eval.beir import development
from posttrain.eval.metrics import exact_match, normalize_answer
from posttrain.retrieve.snapshot import digest, file_digest, write_json


def eligible(paths, excluded, seen_questions, counts, *, columns=None):
    import pyarrow.parquet as pq

    columns = columns or ["id", "question", "context", "answer", "supporting_facts"]
    seen_ids = set()
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
            counts["source_rows"] += len(batch)
            # Filter on IDs before materializing questions, answers or passages in Python.
            positions = [i for i, qid in enumerate(batch.column("id").to_pylist()) if qid not in excluded]
            counts["excluded_ids"] += len(batch) - len(positions)
            if not positions:
                continue
            for row in batch.take(positions).to_pylist():
                key = normalize_answer(row["question"])
                if row["id"] in seen_ids or key in seen_questions:
                    counts["duplicate_questions"] += 1
                    continue
                seen_questions.add(key)
                seen_ids.add(row["id"])
                yield row


def credit_checks(question, docs, candidate):
    """Test title and credit wording independently, without answers or annotations."""
    def base(title):
        return " ".join(re.sub(r" \([^()]+\)$", "", title).casefold().split())

    work = candidate["sources"][-1]
    quoted = {" ".join(t.casefold().split()) for t in re.findall(r'["“]([^"”]+)["”]', question)}
    matches = [doc["title"] for doc in docs if base(doc["title"]) == base(work)]
    title_match = quoted == {base(work)} and matches == [work]

    passages = [doc["text"] for doc in docs if doc["title"] == work]
    role = re.search(r"\b(\w+ by) whom?\s*\?$", question, re.I)
    single = False
    if role and len(passages) == 1:
        text = passages[0]
        mentions = list(re.finditer(r"\b" + re.escape(role[1]) + r"\b", text, re.I))
        if len(mentions) == 1 and not text[:mentions[0].start()].endswith("-"):
            rest = text[mentions[0].end():]
            ending = r"(?:\.(?=\s|$)|(?: and|,) (?:starring|featuring)\b)"
            single = bool(re.match(" " + re.escape(candidate["answer"]) + ending, rest))
    return {"quoted_title": title_match, "single_credit": single}


def summarize_credits(cases):
    exact = sum(c["exact"] for c in cases)
    summary = {}
    for mode, keys in (("baseline", ()), ("quoted_title", ("quoted_title",)),
                       ("single_credit", ("single_credit",)), ("both", ("quoted_title", "single_credit"))):
        kept = [c for c in cases if all(c[k] for k in keys)]
        hits = sum(c["exact"] for c in kept)
        misses = len(kept) - hits
        summary[mode] = {"exact_kept": hits, "inexact_kept": misses, "exact_blocked": exact - hits,
                         "inexact_blocked": len(cases) - exact - misses}
    return summary


def audit(rows, *, credit_cases=None):
    counts, changes, ids = Counter(), [], []
    for row in rows:
        question = row["question"].strip()
        context = row["context"]
        docs = [{"title": title, "text": " ".join(sentences)}
                for title, sentences in zip(context["title"][:9], context["sentences"][:9], strict=True)]
        ids.append(row["id"])
        counts["questions"] += 1

        # Probe every title without using labels to select a candidate. Count credits once per question.
        credits = {}
        aliases = set()
        for doc in docs:
            title = doc["title"]
            suggestion = propose(question, title, docs)
            if suggestion and suggestion["kind"] == "linked_credit":
                credits[suggestion["answer"]] = suggestion
            elif suggestion:
                aliases.add((title, suggestion["answer"]))
        reference = row["answer"].strip()
        for credit, suggestion in credits.items():
            counts["credit_proposals"] += 1
            counts["credit_exact"] += exact_match(credit, reference)
            if credit_cases is not None:
                credit_cases.append({"id": row["id"], "work": suggestion["sources"][-1], "credit": credit,
                                     **credit_checks(question, docs, suggestion),
                                     "exact": bool(exact_match(credit, reference))})
        for title, name in aliases:
            counts["title_expansions"] += 1
            counts["title_only_exact"] += int(exact_match(title, reference) and not exact_match(name, reference))
            counts["expansion_only_exact"] += int(not exact_match(title, reference) and exact_match(name, reference))

        # A separate regression test asks whether an already exact answer survives.
        change = propose(question, reference, docs)
        if change:
            counts["correct_inputs_changed"] += 1
            if not exact_match(change["answer"], reference):
                counts["exact_matches_lost"] += 1
                counts[change["kind"] + "_losses"] += 1
                failure = {"id": row["id"], "reference": reference, "candidate": change}
                if change["kind"] == "linked_credit":
                    support = set(row["supporting_facts"]["title"])
                    outside = change["sources"][-1] not in support
                    complete = support.issubset(p["title"] for p in docs)
                    counts["credit_losses_outside_support"] += int(outside)
                    counts["credit_losses_outside_support_with_all_titles_present"] += int(outside and complete)
                    failure.update(work_outside_support=outside, all_support_titles_present=complete)
                changes.append(failure)
    return {"totals": dict(counts), "question_ids_sha256": digest(ids), "regressions": changes}


def training_inputs():
    dev = development(ROOT)
    manifest = json.loads((ROOT / "data/processed/hotpot_qdrant_v1/manifest.json").read_bytes())
    paths = [ROOT / "data/raw/hotpotqa" / name for name in TRAIN_FILES]
    if manifest["dataset_revision"] != DATASET_REVISION or any(
            file_digest(path) != manifest["source_file_sha256"][name] for path, name in zip(paths, TRAIN_FILES)):
        raise ValueError("Public training snapshot changed")
    reserved = {qid for name in ("eval_ids", "test_ids")
                for qid in json.loads((ROOT / f"data/eval/{name}.json").read_bytes())}
    if digest(sorted(reserved)) != manifest["excluded_ids_sha256"]:
        raise ValueError("Reserved ID list changed")
    excluded = reserved | {q["id"] for q in dev}
    seen = {normalize_answer(q["question"]) for q in dev}
    return paths, excluded, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-credits", action="store_true",
                        help="Compare credit checks against the saved stress test without replacing it.")
    args = parser.parse_args()
    paths, excluded, seen = training_inputs()
    counts = Counter()
    cases = [] if args.check_credits else None
    result = audit(eligible(paths, excluded, seen, counts), credit_cases=cases)
    if counts["source_rows"] != counts["excluded_ids"] + counts["duplicate_questions"] + result["totals"]["questions"]:
        raise ValueError("Question accounting mismatch")
    baseline = ROOT / "artifacts/beir_answer_stress_check.json"
    report = {
        "scope": "Rule stress test on public training contexts outside development and reserved IDs. No Qwen predictions.",
        "inputs": "First nine supplied passages. Reference-preservation and passage-title probes are separate.",
        "dataset_revision": DATASET_REVISION, "selection": dict(counts),
        "rules_sha256": file_digest(ROOT / "src/posttrain/eval/answer_review.py"),
        "excluded_ids_sha256": digest(sorted(excluded)), **result}
    if args.check_credits:
        if json.loads(baseline.read_bytes()) != report:
            raise ValueError("Stress test differs from the saved baseline")
        summary = summarize_credits(cases)
        write_json(ROOT / "artifacts/beir_credit_checks.json", {
            "scope": "Diagnostic on previously reviewed public training examples. No model predictions.",
            "baseline_sha256": file_digest(baseline), "question_ids_sha256": result["question_ids_sha256"],
            "summary": summary, "cases": cases})
        print(json.dumps(summary, indent=2))
        return
    write_json(baseline, report)
    print(json.dumps({"selection": counts, "totals": result["totals"]}, indent=2))


if __name__ == "__main__":
    main()
