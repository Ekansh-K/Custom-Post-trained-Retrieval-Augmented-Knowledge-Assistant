"""Compare default and selective initial retrieval on mixed development questions."""
import argparse
from collections import Counter
from contextlib import closing
from copy import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.check_beir_overlap import measure, summarize_timings
from scripts.check_beir_padding_sample import eligible, select, training_inputs
from posttrain.eval.metrics import normalize_answer
from posttrain.retrieve.beir_service import BeirRetrievalService, load_beir_service
from posttrain.retrieve.snapshot import digest, write_json

MODES = ("default", "selective")
BLOCK_SIZE = 128


def sample_rows(prior):
    paths, excluded, seen = training_inputs()
    counts = Counter()
    rows = select(eligible(paths, excluded, seen, counts, columns=["id", "question", "supporting_facts"]), 1024)
    ids = [r["id"] for r in rows]
    if (len(set(ids)) != len(rows) or excluded.intersection(ids)
            or len({normalize_answer(r["question"]) for r in rows}) != len(rows)
            or digest(rows[:768]) != prior["sample_sha256"]
            or ids[:768] != [r["id"] for r in prior["records"]]):
        raise ValueError("Unexpected development sample")
    manifest = {"scope": "Public training questions for initial retrieval. No model evaluation in sample preparation.",
                "selection": "First 1024 padding-v1 digests after reserved and development exclusions and deduplication.",
                "counts": dict(counts), "excluded_ids_sha256": digest(sorted(excluded)),
                "prior_questions": 768, "additional_questions": 256, "prior_sha256": prior["sample_sha256"],
                "additional_sha256": digest(rows[768:]), "sample_sha256": digest(rows), "ids": ids}
    return rows, manifest


def compare_block(services, rows):
    pending, records = [], []
    for visit in range(2):
        for i, row in enumerate(rows):
            mode = MODES[(i + visit) % 2]
            service = services[mode]
            model = service.env.reranker
            score = model.score
            calls = []

            def capture(pairs):
                calls.append(len(pairs))
                return score(pairs)

            with patch.object(model, "score", capture):
                result, ms = measure(service, row["question"].strip(), mode)
            if (len(result["pool"]) != 20 or len(result["bm25"]) != 60 or not calls or calls[0] != 20
                    or len(calls) > (2 if mode == "selective" else 1)
                    or len(calls) == 2 and calls[1] not in (4, 8, 12, 16, 20)):
                raise ValueError("Unexpected candidate pool or scoring calls")
            titles = [d["title"] for d in result["passages"]]
            item = {"pool_sha256": digest(result["pool"]), "bm25_sha256": digest(result["bm25"]),
                    mode: ms, mode + "_titles": titles, mode + "_sha256": digest(result["passages"])}
            if mode == "selective":
                item["rescored"] = calls[1] if len(calls) == 2 else 0
            if visit == 0:
                pending.append({"id": row["id"], "first": mode, **item})
                continue
            first = pending[i]
            if any(first[k] != item[k] for k in ("pool_sha256", "bm25_sha256")):
                raise ValueError(f"Candidate lists differ for {row['id']}")
            records.append({**first, **item})
    return records


def summarize(records):
    return {**summarize_timings(records, MODES),
            "fallbacks": sum(bool(r["rescored"]) for r in records),
            "changed_passages": sum(r["default_sha256"] != r["selective_sha256"] for r in records),
            "changed_membership": sum(set(r["default_titles"]) != set(r["selective_titles"]) for r in records)}


def checkpoint(services, block, identity, path):
    if not path.exists():
        part = compare_block(services, block)
        write_json(path, {"records": part, "checksum": digest([identity, part])})
        return part
    saved = json.loads(path.read_bytes())
    part = saved["records"]
    if (saved["checksum"] != digest([identity, part])
            or [r["id"] for r in part] != [r["id"] for r in block]):
        raise ValueError(f"Invalid checkpoint {path}")
    return part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Verify and freeze the sample without loading models.")
    args = parser.parse_args()
    prior = json.loads((ROOT / "artifacts/beir_padding_guard.json").read_bytes())
    rows, manifest = sample_rows(prior)
    target = ROOT / "artifacts/beir_selective_sample.json"
    if target.exists() and json.loads(target.read_bytes()) != manifest:
        raise ValueError("Frozen sample changed")
    if not target.exists():
        write_json(target, manifest)
    if args.prepare:
        print(json.dumps({k: v for k, v in manifest.items() if k != "ids"}, indent=2))
        return

    with closing(load_beir_service(ROOT, group_initial_by_length=True)) as selective:
        # Share the warmed models and client. Each service keeps its own retrieval settings.
        index = copy(selective.env)
        index.identity = index.identity.copy()
        for key in ("group_initial_by_length", "grouping_gap", "selective_fallback"):
            del index.identity[key]
        services = {"default": BeirRetrievalService(index), "selective": selective}
        info = {mode: service.describe() for mode, service in services.items()}
        if info["default"] != prior["service"] or info["selective"]["retrieval"]["grouping_gap"] != prior["gap"]:
            raise ValueError("Retrieval settings changed")
        for mode, service in services.items():
            measure(service, "HotpotQA", mode)
        identity = {"sample_sha256": manifest["sample_sha256"], "services": info, "block_size": BLOCK_SIZE}
        folder = ROOT / "scratch/full-beir/selective-live" / digest(identity)
        records = []
        for start in range(0, len(rows), BLOCK_SIZE):
            block = rows[start:start + BLOCK_SIZE]
            path = folder / f"{start:04d}.json"
            records.extend(checkpoint(services, block, identity, path))
            print(f"Verified {len(records)} / {len(rows)}", flush=True)
    report = {**identity, "scope": "Initial service retrieval including source checks. No HTTP or generation.",
              "reserved_final_test_executed": False, "overall": summarize(records),
              "prior": summarize(records[:768]), "additional": summarize(records[768:]),
              "prior_pool_matches": sum(r["pool_sha256"] == ref["pool_sha256"]
                                        for r, ref in zip(records[:768], prior["records"], strict=True)),
              "records": records}
    write_json(ROOT / "artifacts/beir_selective_live.json", report)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
