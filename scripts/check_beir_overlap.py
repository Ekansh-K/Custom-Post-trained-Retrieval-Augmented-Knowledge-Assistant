#!/usr/bin/env python3
"""Compare paired retrieval paths on the same live BEIR service."""
import argparse
from contextlib import closing, nullcontext
from itertools import product
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.eval.beir import development, verified_generation
from posttrain.retrieve.beir_service import load_beir_service
from posttrain.retrieve.snapshot import digest, write_json


OVERLAP = ("serial", "concurrent")
PADDING = ("original", "grouped")


def measure(service, query, mode):
    index = service.env
    hybrid = index.hybrid
    result = {}

    def search(question, query, *, initial):
        if mode == "serial":
            dense, _, _ = index.dense(index.encode(query))
            found = hybrid(question, query, dense, initial=initial)
        else:
            found = hybrid(question, query, initial=initial)
        result.update(found)
        return found

    grouping = patch.dict(index.identity, group_initial_by_length=True) if mode == "grouped" else nullcontext()
    with grouping, patch.object(index, "hybrid", search):
        start = time.perf_counter()
        response = service.retrieve(query)
        ms = (time.perf_counter() - start) * 1000
    passages = [{"title": p["title"], "text": p["text"]} for p in response["passages"]]
    if len(passages) != 3 or passages != result["passages"]:
        raise ValueError("Service returned different evidence")
    return result, ms


def compare(service, rows, *, two_pass=False, modes=OVERLAP):
    pairs = []
    pending = {}
    indices = range(len(rows))
    schedule = product(indices, range(2))
    if two_pass:
        schedule = ((i, visit) for visit in range(2) for i in indices)
    for i, visit in schedule:
        row = rows[i]
        mode = modes[(i + visit) % 2]
        found, ms = measure(service, row["question"], mode)
        if visit == 0:
            pending[i] = (mode, found, ms)
            if two_pass and len(pending) % 16 == 0:
                print(f"First pass {len(pending)} / {len(rows)}", flush=True)
            continue
        first, previous, first_ms = pending.pop(i)
        if previous != found:
            raise ValueError(f"Searches disagree on {row['id']}")
        pairs.append({"id": row["id"], "first": first, first: first_ms, mode: ms,
                      "matches_saved_passages": found["passages"] == row["passages"]})
        if len(pairs) % 16 == 0:
            print(f"Verified {len(pairs)} / {len(rows)} pairs", flush=True)
    return pairs


def summarize_timings(pairs, modes):
    left, right = modes
    baseline = np.array([r[left] for r in pairs])
    trial = np.array([r[right] for r in pairs])

    def timing(values):
        return {"median_ms": round(float(np.median(values)), 3),
                "p95_ms": round(float(np.percentile(values, 95)), 3)}

    by_order = {}
    for first in modes:
        mask = np.array([r["first"] == first for r in pairs])
        if mask.any():
            by_order[first + "_first"] = {
                "queries": int(mask.sum()), left: timing(baseline[mask]), right: timing(trial[mask]),
                right + "_faster": int(np.sum(trial[mask] < baseline[mask]))}

    return {"queries": len(pairs), left: timing(baseline), right: timing(trial),
            "by_order": by_order,
            "median_reduction_percent": round(float(100 * (1 - np.median(trial) / np.median(baseline))), 2),
            "median_paired_saving_ms": round(float(np.median(baseline - trial)), 3),
            right + "_faster": int(np.sum(trial < baseline))}


def summarize(pairs, modes=OVERLAP):
    return {**summarize_timings(pairs, modes),
            "matching_bm25_pool_and_passages": len(pairs),
            "matching_saved_passages": sum(p["matches_saved_passages"] for p in pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-pass", action="store_true",
                        help="Visit every question once before switching paths for each question.")
    parser.add_argument("--padding", action="store_true",
                        help="Compare original and grouped initial batches in two concurrent-search passes.")
    parser.add_argument("--reverse", action="store_true", help="Reverse which padding mode each question sees first.")
    args = parser.parse_args()
    if args.reverse and not args.padding:
        parser.error("--reverse requires --padding")
    modes = PADDING if args.padding else OVERLAP
    order = modes[::-1] if args.reverse else modes
    two_pass = args.two_pass or args.padding
    dev = development(ROOT)
    reference, _ = verified_generation(ROOT)
    saved = json.loads((ROOT / "data/indexes/beir_hotpot_v1/development/initial.json").read_bytes())
    rows = saved["rows"]
    if (digest(rows) != reference["identity"]["initial_sha256"]
            or [(q["id"], q["question"].strip()) for q in dev] != [(r["id"], r["question"]) for r in rows]):
        raise ValueError("Unexpected development reference")
    with closing(load_beir_service(ROOT)) as service:
        if service.env.identity != saved["report"]["identity"]["retrieval"]:
            raise ValueError("Retrieval settings changed")
        for mode in modes:
            measure(service, "HotpotQA", mode)
        print("Warmed both paths", flush=True)
        pairs = compare(service, rows, two_pass=two_pass, modes=order)
        report = {"scope": "Live initial retrieval including source checks, excluding HTTP and generation.",
                  "order": f"{order[0].capitalize()} first on even zero-based rows, {order[1]} first on odd rows.",
                  "intervening_searches": len(rows) - 1 if two_pass else 0,
                  "reference_sha256": digest(rows), "service": service.describe(),
                  "reserved_final_test_executed": False, **summarize(pairs, modes)}
    suffix = "two_pass" if two_pass else "live"
    if args.padding:
        suffix = "padding_reverse" if args.reverse else "padding"
        report["grouped_override"] = {"group_initial_by_length": True}
        report["pairs_ms"] = pairs
    write_json(ROOT / f"scratch/full-beir/overlap/{suffix}_pairs_ms.json", pairs)
    write_json(ROOT / f"artifacts/beir_search_overlap_{suffix}.json", report)
    print(json.dumps(summarize(pairs, modes), indent=2))


if __name__ == "__main__":
    main()
