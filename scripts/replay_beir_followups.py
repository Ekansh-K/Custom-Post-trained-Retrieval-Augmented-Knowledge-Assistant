#!/usr/bin/env python3
"""Replay saved development searches to trace misses or compare follow-up queries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import missing_support
from posttrain.eval.beir import development, open_retrieval, saved_packets, verified_generation
from posttrain.eval.metrics import exact_match
from posttrain.retrieve.snapshot import digest, write_json
from posttrain.rl.gated_eval_runner import deduplicate_passages


def saved_inputs(root, report):
    key = report["identity"]["initial_sha256"]
    initial = json.loads((root / "data/indexes/beir_hotpot_v1/development/initial.json").read_bytes())["rows"]
    if digest(initial) != key:
        raise ValueError("Initial rankings changed")
    return initial, saved_packets(root, report)


def ranks(search, title):
    return {key: search[key].index(title) + 1 if title in search[key] else None
            for key in ("bm25", "exact", "pool")}


def stage(history):
    if any(row["pool"] for row in history):
        return "outside_top_three"
    if any(row["bm25"] or row["exact"] for row in history):
        return "outside_fusion_pool"
    return "absent_from_both_searches"


def replay(index, question, queries, saved):
    if question != saved["question"] or set(queries) != set(saved["followups"]):
        raise ValueError("Follow-up queries do not match the saved packet")
    searches = []
    for query in queries:
        dense, _, _ = index.dense(index.encode(query))
        result = index.hybrid(question, query, dense, initial=False)
        if result["passages"] != saved["followups"][query]:
            raise ValueError(f"Follow-up passages changed for {saved['id']}")
        searches.append({**result, "exact": dense})
    return searches


def trace(index, dev, report, initial, packets):
    if digest(index.identity) != report["identity"]["pipeline_fingerprint"]:
        raise ValueError("Retrieval settings or index differ from the saved run")
    rows, counts, best, followup_only = [], Counter(), Counter(), Counter()
    for gold, row, first in zip(dev, report["results"], initial, strict=True):
        qid, question = gold["id"], gold["question"].strip()
        response = row["response"]
        if (row["id"] != qid or first["id"] != qid or first["question"] != question
                or response["question"] != question or row["gold"] != gold["answer"]):
            raise ValueError("Development questions are misaligned")
        if exact_match(response["answer"], gold["answer"]):
            continue
        docs = {p["title"]: p["text"] for p in response["passages"]}
        missing = sorted({fact["title"] for fact in missing_support(gold, docs)})
        if not missing:
            continue
        if set(missing).intersection(docs):
            raise ValueError("A missing sentence in a returned title is not a ranking miss")
        queries = response["search_queries"]
        searches = replay(index, question, queries, packets[qid])
        counts["questions"] += 1
        counts["with_followups"] += int(bool(queries))
        counts["verified_searches"] += len(searches)
        counts["verified_passages"] += sum(len(s["passages"]) for s in searches)
        titles = {}
        for title in missing:
            history = [ranks(s, title) for s in [first, *searches]]
            best[stage(history)] += 1
            if searches:
                followup_only[stage(history[1:])] += 1
            counts["first_found_on_followup"] += int(stage(history[:1]) == "absent_from_both_searches"
                                                     and stage(history) != "absent_from_both_searches")
            titles[title] = history
        rows.append({"id": qid, "queries": [question, *queries], "missing_title_ranks": titles})
        print(f"{len(rows)} questions, {counts['verified_searches']} verified follow-ups", flush=True)
    return {"totals": dict(counts), "best_stage_all_searches": dict(best),
            "best_stage_followups_only": dict(followup_only), "questions": rows}


def combined_search(index, question, query):
    # Put the new terms first in case the embedding tokenizer truncates the question.
    combined = f"{query}\n{question}"
    dense, _, _ = index.dense(index.encode(combined))
    result = index.hybrid(question, query, dense, initial=False, lexical_query=combined)
    return result["passages"]


def unseen_searches(index, question, queries, saved):
    """Reuse saved results unless a repeated title requires the rest of the ranking."""
    seen = {p["title"] for p in saved["initial"]}
    extra, ranks = [], []
    k = index.identity["passages_returned"]
    for query in queries:
        original = saved["followups"][query]
        ranked = original
        if any(doc["title"] in seen for doc in original):
            dense, _, _ = index.dense(index.encode(query))
            _, _, ranked = index.rank_hybrid(question, query, dense, initial=False)
            if ranked[:k] != original:
                raise ValueError(f"Original follow-up results changed for {saved['id']}")
        chosen = []
        for rank, doc in enumerate(ranked, 1):
            if doc["title"] in seen:
                continue
            seen.add(doc["title"])
            extra.append(doc)
            chosen.append(rank)
            if len(chosen) == k:
                break
        if len(chosen) != k:
            raise ValueError("Insufficient unique follow-up candidates")
        ranks.append(chosen)
    return extra, ranks


def compare_queries(index, dev, report, packets, *, skip_seen=False):
    if digest(index.identity) != report["identity"]["pipeline_fingerprint"]:
        raise ValueError("Retrieval settings or index differ from the saved run")
    totals, rows, returned = Counter(), [], []
    for gold, row in zip(dev, report["results"], strict=True):
        qid, question = gold["id"], gold["question"].strip()
        saved, response = packets[qid], row["response"]
        queries = response["search_queries"]
        if (row["id"] != qid or saved["question"] != question or response["question"] != question
                or set(queries) != set(saved["followups"])):
            raise ValueError("Development question or saved searches changed")
        original = [p for query in queries for p in saved["followups"][query]]
        baseline = deduplicate_passages(saved["initial"], original, max_passages=9)
        if baseline != [{"title": p["title"], "text": p["text"]} for p in response["passages"]]:
            raise ValueError("Saved passages differ from the verified answer")

        if skip_seen:
            extra, ranks = unseen_searches(index, question, queries, saved)
            totals["searches_with_replacements"] += sum(max(r) > len(r) for r in ranks)
        else:
            extra = [p for query in queries for p in combined_search(index, question, query)]
        returned.extend(extra)
        trial = deduplicate_passages(saved["initial"], extra, max_passages=9)
        if skip_seen and (len(trial) != len(saved["initial"]) + len(extra)
                          or any(p not in trial for p in baseline)):
            raise ValueError("Skipping repeated titles dropped or truncated a passage")
        before = missing_support(gold, {p["title"]: p["text"] for p in baseline})
        after = missing_support(gold, {p["title"]: p["text"] for p in trial})
        totals["questions"] += 1
        totals["complete_before"] += int(not before)
        totals["complete_after"] += int(not after)
        if not queries:
            continue
        totals["questions_with_followups"] += 1
        totals["searches"] += len(queries)
        totals["followup_complete_before"] += int(not before)
        totals["followup_complete_after"] += int(not after)
        totals["gained"] += int(bool(before) and not after)
        totals["lost"] += int(not before and bool(after))
        totals["missing_sentences_before"] += len(before)
        totals["missing_sentences_after"] += len(after)
        totals["new_titles_before"] += len(baseline) - len(saved["initial"])
        totals["new_titles_after"] += len(trial) - len(saved["initial"])
        case = {"id": qid, "question": question, "queries": queries,
                "original_titles": [p["title"] for p in baseline],
                "missing_before": before, "missing_after": after}
        case["unseen_titles" if skip_seen else "combined_titles"] = [p["title"] for p in trial]
        if skip_seen:
            case["selected_ranks"] = ranks
        rows.append(case)
        if len(rows) % 10 == 0:
            print(f"{len(rows)} questions with follow-ups, {len(returned)} passages", flush=True)
    index.verify_evidence(returned)
    totals["verified_passages"] = len(returned)
    return {"totals": dict(totals), "questions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-queries", action="store_true",
                      help="Append the original question to each saved follow-up for BM25 and dense retrieval")
    mode.add_argument("--skip-seen", action="store_true",
                      help="Select the three highest-ranked unseen titles on each saved follow-up")
    args = parser.parse_args()
    report, check = verified_generation(ROOT)
    dev = development(ROOT)
    initial, packets = saved_inputs(ROOT, report)
    with open_retrieval(ROOT) as index:
        if args.compare_queries or args.skip_seen:
            result = compare_queries(index, dev, report, packets, skip_seen=args.skip_seen)
            if result["totals"]["complete_before"] != check["support_sentence_coverage"]["final_support"]:
                raise ValueError("Baseline coverage changed")
            scope = "Fixed development follow-ups. Retrieval only. No new Qwen answers."
            if args.skip_seen:
                name = "beir_unseen_followups"
                method = "Keep the first three unseen titles in each reranked pool. Selected ranks start at one."
            else:
                name = "beir_combined_queries"
                method = "Append a newline and the original question to each follow-up for BM25 and dense search. Keep the reranker input unchanged."
        else:
            result = trace(index, dev, report, initial, packets)
            name = "beir_followup_replay"
            scope = "Development misses with incomplete evidence. Follow-up rankings are reconstructed."
            method = "One rank per query in order, starting with the original question. Ranks start at 1. Null means outside the list."
    write_json(ROOT / f"artifacts/{name}.json", {
        "scope": scope, "method": method,
        "report_sha256": check["report_sha256"], "identity": report["identity"], **result})
    print(json.dumps({k: v for k, v in result.items() if k != "questions"}, indent=2))


if __name__ == "__main__":
    main()
