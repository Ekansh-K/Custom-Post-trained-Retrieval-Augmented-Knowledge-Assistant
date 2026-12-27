#!/usr/bin/env python3
"""Check three development examples against a connected full-index Kaggle runtime."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.api.schemas import AnswerResponse, SourceResponse
from posttrain.eval.metrics import exact_match
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS
from posttrain.retrieve.snapshot import digest, write_json

CASES = [
    ("The Oberoi family is part of a hotel company that has a head office in what city?", "Delhi"),
    ("Where is the company that purchased Aixam based in?", "Roseau, Minnesota, USA"),
    ("Which 1999 French Open - Women's Doubles runner-up was born in Russia on 7 June 1981?", "Anna Kournikova"),
]


def check(http, corpus, question, expected):
    result = http.post("/v1/answer", json={"question": question}).raise_for_status()
    answer = AnswerResponse.model_validate(result.json())
    assert answer.question == question and answer.model == MODEL and answer.policy == POLICY
    assert answer.index_fingerprint == corpus["index_fingerprint"]
    assert answer.pipeline_fingerprint == digest([corpus["pipeline_fingerprint"], MODEL, ADAPTER_SHA256, SETTINGS])
    assert answer.abstained == (not answer.answer)
    ids = []
    for rank, passage in enumerate(answer.passages, 1):
        path = f"/v1/sources/{passage.source_id}"
        assert passage.rank == rank and passage.source_url == path
        source = SourceResponse.model_validate(http.get(path).raise_for_status().json())
        assert source.index_fingerprint == answer.index_fingerprint
        assert source.source.model_dump() == passage.model_dump(exclude={"rank"})
        ids.append(str(passage.source_id))
    assert len(ids) == len(set(ids))
    return {"question": question, "reference": expected, "answer": answer.answer,
            "exact_match": bool(exact_match(answer.answer, expected)), "search_queries": answer.search_queries,
            "verified_source_ids": ids, "elapsed_ms": round(answer.elapsed_ms, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=185) as http:
        status = http.get("/v1/generation").raise_for_status().json()
        corpus = http.get("/v1/corpus").raise_for_status().json()
        if not status["ready"] or status.get("runtime") != "kaggle" or corpus["baseline_kind"] != "beir_hotpot_v1":
            parser.error("Start the full BEIR API with --kaggle and connect the private notebook in the UI.")
        results = []
        for question, expected in CASES:
            row = check(http, corpus, question, expected)
            results.append(row)
            print(row["answer"], len(row["search_queries"]), "follow-ups,", len(row["verified_source_ids"]), "sources")
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Selected development questions for live integration checks only.",
              "corpus": corpus, "model": MODEL, "policy": POLICY, "adapter_sha256": ADAPTER_SHA256,
              "results": results}
    write_json(ROOT / "artifacts/live_generation_smoke.json", report)
    if not all(r["exact_match"] for r in results) or {len(r["search_queries"]) for r in results} != {0, 1, 2}:
        raise SystemExit("Answer or follow-up coverage changed. Inspect the saved report.")


if __name__ == "__main__":
    main()
