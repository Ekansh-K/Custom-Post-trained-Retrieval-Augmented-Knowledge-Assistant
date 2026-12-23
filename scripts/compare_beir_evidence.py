#!/usr/bin/env python3
"""Compare saved evidence and replay initial searches with fixed default follow-ups."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import missing_support
from posttrain.eval.beir import development, load_candidates, saved_packets, verified_development_runs
from posttrain.eval.beir_extraction import TRIALS, build_inputs, dry_run, score_extraction
from posttrain.eval.beir_round import CONFIG_SHA256
from posttrain.eval.metrics import exact_match
from posttrain.generate.run import _render_prompt
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS
from posttrain.retrieve.snapshot import digest, write_json
from posttrain.rl.gated_eval_runner import deduplicate_passages
from posttrain.rl.trajectory import search_prompt

LIMIT = SETTINGS["max_passages"]


def gaps(gold, passages):
    docs = {p["title"]: p["text"] for p in passages}
    return {(f["title"], f["sent_id"]) for f in missing_support(gold, docs)}


def reconstruct(gold, row, packet):
    response = row["response"]
    queries = response["search_queries"]
    if (row["id"] != gold["id"] or packet["id"] != gold["id"]
            or packet["question"] != gold["question"].strip() or response["question"] != packet["question"]
            or row["gold"] != gold["answer"] or row["em"] != exact_match(response["answer"], gold["answer"])
            or set(queries) != set(packet["followups"])):
        raise ValueError("Development question, answer or searches changed")
    extra = [p for q in queries for p in packet["followups"][q]]
    final = deduplicate_passages(packet["initial"], extra, max_passages=LIMIT)
    if final != [{"title": p["title"], "text": p["text"]} for p in response["passages"]]:
        raise ValueError("Reconstructed passages differ from the saved answer")
    return final, extra


def recovery(gold, rows, packets, finals):
    # One source per title in this index. With annotations, only the supporting titles need slots.
    titles = {f["title"] for f in gold["supporting_facts"]}
    if len(titles) > LIMIT:
        raise ValueError("Supporting titles exceed the passage budget")
    pool = list(finals[0])
    stages = {"initial": [], "same_query": [], "new_query": []}
    for packet, final in zip(packets[1:], finals[1:], strict=True):
        stages["initial"].extend(packet["initial"])
        for query, docs in packet["followups"].items():
            stage = "same_query" if query in packets[0]["followups"] else "new_query"
            stages[stage].extend(p for p in docs if p in final)
    source = "incomplete"
    for stage, docs in stages.items():
        pool.extend(docs)
        if not gaps(gold, pool):
            source = stage
            break
    full = [i for i, docs in enumerate(finals) if not gaps(gold, docs)]
    exact = [i for i, row in enumerate(rows) if row["em"]]
    return {"id": gold["id"], "question": gold["question"].strip(), "source": source,
            "missing_before": sorted(gaps(gold, finals[0])), "still_missing": sorted(gaps(gold, pool)),
            "complete_runs": full, "exact_runs": exact,
            "followups": [r["response"]["search_queries"] for r in rows]}


def validated_titles(row, ranking):
    titles = ranking["rrf20"]
    if (len(titles) != 20 or len(set(titles)) != 20 or set(titles) != set(row["pool"])
            or titles[:3] != [p["title"] for p in row["passages"]]):
        raise ValueError("Saved ranking differs from the default pool or top three")
    return titles[:5]


def extended_initial(report):
    root = ROOT / "data/indexes/beir_hotpot_v1"
    rows = json.loads((root / "development/initial.json").read_bytes())["rows"]
    pools = json.loads((root / "development/pool_rankings.json").read_bytes())
    if (digest(rows) != report["identity"]["initial_sha256"] or pools["reference_sha256"] != digest(rows)
            or report["model"] != MODEL):
        raise ValueError("Initial retrieval or model differs from the verified default run")
    titles = {r["id"]: validated_titles(r, ranking) for r, ranking in zip(rows, pools["rankings"], strict=True)}
    print("Verifying candidate texts against the local index", flush=True)
    texts, _ = load_candidates(root, rows, report["identity"])
    initial = {qid: [{"title": t, "text": texts[t]} for t in ordered] for qid, ordered in titles.items()}
    return initial, digest(pools)


def prompt_stats(lengths):
    limit = SETTINGS["max_context"]
    return {"total": sum(lengths), "median": median(lengths), "maximum": max(lengths),
            "truncated": sum(n >= limit for n in lengths),
            "over_answer_budget": sum(n + SETTINGS["extractor_tokens"] > limit for n in lengths)}


def check_extractor(report):
    identity = report["identity"]
    pipeline = digest([identity["pipeline_fingerprint"], MODEL, ADAPTER_SHA256, SETTINGS])
    if (report["model"] != MODEL or report["policy"] != POLICY or report["adapter_sha256"] != ADAPTER_SHA256
            or report["adapter_config_sha256"] != CONFIG_SHA256):
        raise ValueError("Saved extractor identity differs from the configured model or adapter")
    for row in report["results"]:
        response = row["response"]
        if (response["model"] != MODEL or response["policy"] != POLICY
                or response["index_fingerprint"] != identity["index_fingerprint"]
                or response["pipeline_fingerprint"] != pipeline):
            raise ValueError("Saved response uses a different extraction pipeline")


def prompt_key(tokenizer, question, docs):
    rendered = _render_prompt(tokenizer, tokenizer, search_prompt(question, docs))
    tokens = tuple(tokenizer.encode(rendered, add_special_tokens=False))
    # Require both token identity and the original ordered text, even if tokenization normalizes it.
    return tokens, tuple((p["title"], p["text"]) for p in docs)


def record_reuse(audit, rows, saved_keys, trial_keys, matches=None):
    """Compare prompts only within one verified question. Count each pending input once."""
    sources = {}
    for i, key in enumerate(saved_keys):
        sources.setdefault(key, []).append(i)
    groups = {}
    for name, key in trial_keys.items():
        groups.setdefault(key, []).append(name)
    for key in dict.fromkeys([*groups, *sources]):
        indices = sources.get(key, [])
        responses = [rows[i]["response"] for i in indices]
        conflict = len({(r["answer"], r["stop_reason"]) for r in responses}) > 1
        eligible = bool(indices) and not conflict and all(
            r["answer"].strip() and not r["abstained"] and r["stop_reason"] in ("answer", "answer_after_limit")
            for r in responses)
        audit["saved_unique"] += int(bool(indices))
        audit["saved_repeated"] += int(len(indices) > 1)
        audit["conflicts"] += int(conflict)
        if key not in groups:
            continue
        if eligible and matches is not None and any(name in TRIALS for name in groups[key]):
            matches[rows[0]["id"], digest(key)] = indices[0]
        if not eligible:
            audit["pending"].append({"id": rows[0]["id"], "trials": groups[key], "prompt_sha256": digest(key),
                                     "reason": "conflict" if conflict else "ineligible" if indices else "unseen"})
        for name in groups[key]:
            counts = audit["trials"].setdefault(name, Counter())
            counts["needs_generation"] += int(not eligible)
            counts["matched"] += int(eligible)
            if eligible:
                before, after = rows[0]["em"], rows[indices[0]]["em"]
                counts["same_as_default"] += int(0 in indices)
                counts["matches_with_default_followup"] += int(bool(rows[0]["response"]["search_queries"]))
                counts["default_exact"] += before
                counts["matched_exact"] += after
                counts["gains"] += int(after > before)
                counts["losses"] += int(after < before)


def compare(dev, runs, saved, *, initial=None, tokenizer=None, extraction_inputs=None, matches=None):
    totals = Counter(initial=0, same_query=0, new_query=0, incomplete=0)
    cases = []
    trials = {}
    lengths = {}
    audit = {"saved_unique": 0, "saved_repeated": 0, "conflicts": 0, "trials": {}, "pending": []}
    changes = []
    for gold, *rows in zip(dev, *runs, strict=True):
        packets = [s[gold["id"]] for s in saved]
        finals, extras = zip(*(reconstruct(gold, r, s) for r, s in zip(rows, packets, strict=True)))
        texts = {}
        for packet, extra in zip(packets, extras, strict=True):
            for p in packet["initial"] + extra:
                if texts.setdefault(p["title"], p["text"]) != p["text"]:
                    raise ValueError("Conflicting passage text across runs")
        before = gaps(gold, finals[0])
        totals["questions"] += 1
        if before and not rows[0]["em"]:
            case = recovery(gold, rows, packets, finals)
            cases.append(case)
            totals["incomplete_misses"] += 1
            totals[case["source"]] += 1
            totals["complete_before_any_cap"] += int(not missing_support(gold, texts))
            totals["complete_in_any_run"] += int(bool(case["complete_runs"]))
            totals["exact_in_any_run"] += int(bool(case["exact_runs"]))
            totals["exact_and_complete_in_same_run"] += int(bool(set(case["exact_runs"]) & set(case["complete_runs"])))

        # No labels enter the replay. Only the initial fetch varies. Follow-ups stay in their original order.
        candidates = {"default": finals[0], "initial_40_3": packets[1]["initial"] + extras[0],
                      "initial_40_5": packets[2]["initial"] + extras[0],
                      "append_40_5": finals[0] + packets[2]["initial"]}
        if initial is not None:
            top = initial[gold["id"]]
            if top[:3] != packets[0]["initial"] or len(top) != 5:
                raise ValueError("Extended search does not preserve the default initial passages")
            for k in (4, 5):
                candidates[f"initial_20_{k}"] = top[:k] + extras[0]
        trial_keys = {}
        for name, docs in candidates.items():
            selected = deduplicate_passages(docs, [], max_passages=LIMIT)
            if tokenizer is not None:
                key = prompt_key(tokenizer, packets[0]["question"], selected)
                trial_keys[name] = key
                if extraction_inputs is not None and name in TRIALS:
                    extraction_inputs[gold["id"], name] = (packets[0]["question"], key)
                lengths.setdefault(name, []).append(len(key[0]))
            after = gaps(gold, selected)
            counts = trials.setdefault(name, Counter())
            counts["complete"] += int(not after)
            counts["gains"] += int(bool(before) and not after)
            counts["gains_on_misses"] += int(bool(before) and not after and not rows[0]["em"])
            counts["losses"] += int(not before and bool(after))
            counts["sentences_gained"] += len(before - after)
            counts["sentences_lost"] += len(after - before)
            counts["passages"] += len(selected)
            dropped = len({p["title"] for p in docs}) - len(selected)
            counts["questions_truncated"] += int(dropped > 0)
            counts["passages_dropped"] += dropped
            counts["sentences_lost_to_limit"] += len(after - gaps(gold, docs))
            if after != before:
                changes.append({"id": gold["id"], "trial": name, "baseline_exact": bool(rows[0]["em"]),
                                "gained": sorted(before - after), "lost": sorted(after - before)})
        if tokenizer is not None:
            keys = [prompt_key(tokenizer, packets[0]["question"], docs) for docs in finals]
            record_reuse(audit, rows, keys, trial_keys, matches)
    result = {"totals": dict(totals), "fixed_followups": trials, "incomplete_misses": cases, "changes": changes}
    if lengths:
        audit["unique_pending"] = len(audit["pending"])
        result["reuse"] = audit
        result["final_prompt_tokens"] = {name: prompt_stats(sizes) for name, sizes in lengths.items()}
    return result


def prepare_extraction(root, inventory, inputs, tokenizer):
    previous = json.loads((root / "artifacts/beir_prompt_reuse.json").read_bytes())
    if previous != inventory:
        raise ValueError("Saved prompt inventory differs from the verified replay")
    rows = build_inputs(inventory, inputs)
    identity = {k: inventory[k] for k in ("model", "adapter_sha256", "adapter_config_sha256", "policy", "settings")}
    packet = {"identity": identity, "rows": rows}
    check = dry_run(rows, tokenizer)
    fingerprint = digest(packet)
    path = Path("scratch/full-beir/extraction") / fingerprint[:16] / "input.json"
    write_json(root / path, packet)
    if json.loads((root / path).read_bytes()) != packet:
        raise ValueError("Saved extraction inputs differ from the checked packet")
    counts = {t: inventory["trials"][t]["needs_generation"] for t in TRIALS}
    summary = {"scope": "Local scripted check of final prompts only. No model predictions.",
               "input": path.as_posix(), "packet_sha256": fingerprint, "inventory_sha256": digest(inventory),
               "pending_by_trial": counts, "shared": sum(counts.values()) - len(rows), **check}
    write_json(root / "artifacts/beir_extraction_check.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt-cost", action="store_true",
                      help="Replay saved rankings, count prompt tokens and check for matching saved answers offline.")
    mode.add_argument("--prepare-extraction", action="store_true",
                      help="Verify the prompt inventory and dry-run the pending five-passage inputs locally.")
    mode.add_argument("--score-extraction", action="store_true",
                      help="Check both five-passage trials and score them only with a complete Qwen checkpoint.")
    args = parser.parse_args()
    reports, records = verified_development_runs(ROOT)
    dev = development(ROOT)
    runs = [r["results"] for r in reports]
    packets = [saved_packets(ROOT, r) for r in reports]
    if args.prompt_cost or args.prepare_extraction or args.score_extraction:
        from transformers import AutoTokenizer

        for report in reports:
            check_extractor(report)
        initial, pool_digest = extended_initial(reports[0])
        tokenizer = AutoTokenizer.from_pretrained(MODEL["model_id"], revision=MODEL["revision"], local_files_only=True)
        inputs = {} if args.prepare_extraction or args.score_extraction else None
        matches = {} if args.score_extraction else None
        result = compare(dev, runs, packets, initial=initial, tokenizer=tokenizer, extraction_inputs=inputs,
                         matches=matches)
        result.pop("incomplete_misses")
        audit = result.pop("reuse")
        inventory = {
            "scope": "Development only. Reconstructed final prompts with fixed follow-ups. "
                     "Paired scores cover matching prompts only. No new generation.",
            "model": MODEL, "adapter_sha256": ADAPTER_SHA256, "adapter_config_sha256": CONFIG_SHA256,
            "policy": POLICY, "settings": SETTINGS, "pool_rankings_sha256": pool_digest, "runs": records, **audit}
        if args.prepare_extraction:
            print(json.dumps(prepare_extraction(ROOT, inventory, inputs, tokenizer), indent=2))
            return
        if args.score_extraction:
            print(json.dumps(score_extraction(ROOT, dev, runs, inventory, inputs, matches), indent=2))
            return
        write_json(ROOT / "artifacts/beir_prompt_reuse.json", inventory)
        print(json.dumps({k: v for k, v in audit.items() if k != "pending"}, indent=2))
        write_json(ROOT / "artifacts/beir_prompt_cost.json", {
            "scope": "Saved development rankings with default follow-ups. Final prompts only. No answer generation.",
            "model": MODEL, "settings": SETTINGS, "pool_rankings_sha256": pool_digest, "runs": records, **result})
        print(json.dumps({k: v for k, v in result.items() if k != "changes"}, indent=2))
        return
    result = compare(dev, runs, packets)
    write_json(ROOT / "artifacts/beir_evidence_replay.json", {
        "scope": "Development only. Run indices start at zero. The upper bound uses annotated titles. "
                 "Fixed follow-up trials use no labels for selection and generate no answers.",
        "max_passages": LIMIT, "runs": records, **result})
    print(json.dumps({k: result[k] for k in ("totals", "fixed_followups")}, indent=2))


if __name__ == "__main__":
    main()
