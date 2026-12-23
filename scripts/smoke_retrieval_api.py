#!/usr/bin/env python3
"""Check the running local API with real models and record its HTTP contract."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx
from posttrain.api.schemas import RetrieveResponse, SourceResponse
from posttrain.retrieve.snapshot import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    question = "The Oberoi family is part of a hotel company that has a head office in what city?"
    with httpx.Client(base_url=args.base_url, timeout=30) as http:
        http.get("/healthz").raise_for_status()
        ready = http.get("/readyz")
        ready.raise_for_status()
        corpus = http.get("/v1/corpus")
        corpus.raise_for_status()
        info = corpus.json()
        assert info["answer_generation"] is False
        generation = http.get("/v1/generation")
        generation.raise_for_status()
        assert generation.json()["ready"] is False
        answer_unavailable = http.post("/v1/answer", json={"question": question})
        assert answer_unavailable.status_code == 503
        http.get("/docs").raise_for_status()
        interface = http.get("/")
        interface.raise_for_status()
        assert 'id="search-form"' in interface.text and 'id="source-dialog"' in interface.text
        for asset in ("/assets/app.js", "/assets/app.css"):
            http.get(asset).raise_for_status()
        spec = http.get("/openapi.json")
        spec.raise_for_status()
        assert "/v1/retrieve" in spec.json()["paths"]
        results, checked_sources = [], set()
        for request in ({"query": question}, {"query": "The Oberoi Group", "question": question}):
            response = http.post("/v1/retrieve", json=request)
            response.raise_for_status()
            result = RetrieveResponse.model_validate(response.json())
            assert result.index_fingerprint == info["index_fingerprint"]
            assert result.pipeline_fingerprint == info["pipeline_fingerprint"]
            for passage in result.passages:
                source_response = http.get(passage.source_url)
                source_response.raise_for_status()
                source = SourceResponse.model_validate(source_response.json())
                assert source.index_fingerprint == result.index_fingerprint
                assert source.source.model_dump() == passage.model_dump(exclude={"rank"})
                checked_sources.add(str(passage.source_id))
            results.append(result.model_dump(mode="json"))
        assert results[0]["search_type"] == "initial" and results[1]["search_type"] == "followup"
        assert results[0]["request_id"] != results[1]["request_id"]
        validation = http.post("/v1/retrieve", json={"query": " "}).status_code
        oversized = http.post("/v1/retrieve", content=b"x" * (32 * 1024 + 1)).status_code
        missing = http.get("/v1/sources/00000000-0000-0000-0000-000000000000").status_code
        assert (validation, oversized, missing) == (422, 413, 404)
        report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "base_url": args.base_url,
                  "corpus": info, "ready": ready.json(), "source_lookups_verified": len(checked_sources),
                  "initial_search": results[0], "followup_search": results[1],
                  "invalid_request_status": validation, "oversized_request_status": oversized,
                  "unknown_source_status": missing, "openapi_verified": True, "search_interface_assets_verified": True,
                  "generation_executed": False,
                  "generation_status": generation.json(), "answer_unavailable_status": answer_unavailable.status_code,
                  "packages": {p: importlib.metadata.version(p) for p in ("fastapi", "starlette", "uvicorn", "pydantic")}}
        filename = "beir_retrieval_api_smoke.json" if info["baseline_kind"] == "beir_hotpot_v1" else "retrieval_api_smoke.json"
        write_json(ROOT / "artifacts" / filename, report)
        print(f"HTTP checks passed: {info['document_count']} passages, initial and follow-up retrieval, "
              f"{len(checked_sources)} verified source IDs, validation, and OpenAPI.")


if __name__ == "__main__":
    main()
