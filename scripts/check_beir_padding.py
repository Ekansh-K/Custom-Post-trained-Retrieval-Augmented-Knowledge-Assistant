"""Compare original and length-grouped batches on verified BEIR development pools."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.eval.beir import development, grouped_scores, length_order, load_candidates
from posttrain.retrieve.snapshot import digest, write_json
from posttrain.rl.upgraded_eval_runner import CrossEncoderReranker


def padding_counts(model, pools):
    size = model.batch_size
    totals = {"unpadded": 0, "original": 0, "grouped": 0}
    for pairs in pools:
        lengths = list(map(len, model.tok(pairs, truncation=True, max_length=model.max_length)["input_ids"]))
        totals["unpadded"] += sum(lengths)
        for mode in ("original", "grouped"):
            if mode == "grouped":
                lengths = [lengths[i] for i in length_order(pairs)]
            for start in range(0, len(lengths), size):
                batch = lengths[start:start + size]
                totals[mode] += len(batch) * max(batch)
    return totals


def compare(model, rows, pools):
    times = np.zeros((2, len(rows)))
    scores = np.zeros((2, len(rows), len(pools[0])))
    for _ in range(2):
        model.score(pools[0])
        grouped_scores(model, pools[0])
    for turn in range(2):
        for i, pairs in enumerate(pools):
            grouped = (turn + i) % 2
            start = perf_counter()
            values = grouped_scores(model, pairs) if grouped else model.score(pairs)[0]
            times[grouped, i] = (perf_counter() - start) * 1000
            scores[grouped, i] = values
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite reranker scores")
    ranks = np.argsort(-scores, axis=2, kind="stable")
    changed = []
    for i, row in enumerate(rows):
        original, grouped = [[row["pool"][j] for j in mode[i, :3]] for mode in ranks]
        if original != [p["title"] for p in row["passages"]]:
            raise ValueError(f"Baseline changed at question {i}")
        if original != grouped:
            changed.append({"id": row["id"], "original": original, "grouped": grouped})
    delta = np.abs(scores[0] - scores[1])
    return {"queries": len(rows), "scores": delta.size, "changed_scores": int(np.count_nonzero(delta)),
            "max_abs_delta": float(delta.max()), "changed_top3": changed,
            "faster_queries": int(np.sum(times[1] < times[0])),
            "timing_ms": {name: {"median": float(np.median(t)), "p95": float(np.percentile(t, 95))}
                          for name, t in zip(("original", "grouped"), times)},
            "pairs_ms": times.T.round(3).tolist()}


def main():
    root = ROOT / "data/indexes/beir_hotpot_v1"
    saved = json.loads((root / "development/initial.json").read_bytes())
    report, rows = saved["report"], saved["rows"]
    if (report != json.loads((ROOT / "artifacts/beir_retrieval_development.json").read_bytes())
            or digest(rows) != report["rows_sha256"]
            or [r["id"] for r in rows] != [q["id"] for q in development(ROOT)]):
        raise ValueError("Development reference changed")
    identity = report["identity"]["retrieval"]
    docs, _ = load_candidates(root, rows, identity)
    pools = [[[r["question"], t + " " + docs[t]] for t in r["pool"]] for r in rows]
    model = CrossEncoderReranker(**identity["reranker"], max_length=512)
    if any(model.loading_info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Incomplete reranker weights")
    result = compare(model, rows, pools)
    result["tokens"] = padding_counts(model, pools)
    result.update(scope="Initial reranking only. Two alternating passes, original first on even rows.",
                  reference_sha256=report["rows_sha256"], reranker=identity["reranker"])
    write_json(ROOT / "artifacts/beir_rerank_padding.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "pairs_ms"}, indent=2))


if __name__ == "__main__":
    main()
