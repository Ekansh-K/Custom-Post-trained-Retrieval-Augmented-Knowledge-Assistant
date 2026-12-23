#!/usr/bin/env python3
"""Measure what exact-title links add to the saved full-index development answers."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys

import yaml
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import missing_support
from posttrain.eval.beir import development, verified_generation
from posttrain.eval.metrics import exact_match
from posttrain.retrieve.beir_service import BeirIndex, BeirRetrievalService
from posttrain.retrieve.snapshot import write_json


def check(service, report, baseline):
    fingerprint = service.ready()["index_fingerprint"]
    if report["identity"]["index_fingerprint"] != fingerprint:
        raise ValueError("The full collection differs from the evaluated index")
    totals, links = Counter(), []
    for gold, row in zip(development(ROOT), report["results"], strict=True):
        response = row["response"]
        if (row["id"] != gold["id"] or response["question"] != gold["question"].strip()
                or response["index_fingerprint"] != fingerprint):
            raise ValueError("Development row or index mismatch")
        docs = {p["title"]: p["text"] for p in response["passages"]}
        before = missing_support(gold, docs)
        em = exact_match(response["answer"], gold["answer"])
        totals["questions"] += 1
        totals["exact_matches"] += em
        totals["complete_in_model_context"] += int(not before)
        totals["exact_with_complete_context"] += int(em and not before)
        link = service.related_article(response)
        if link:
            result = service.source(link["source_id"])
            doc = result["source"]
            if (result["index_fingerprint"] != fingerprint or doc["title"] in docs
                    or any(doc[k] != v for k, v in link.items())):
                raise ValueError("Related article does not match its link")
            docs[doc["title"]] = doc["text"]
            totals["links"] += 1
            totals["links_for_non_exact_answers"] += int(not em)
        after = missing_support(gold, docs)
        totals["complete_with_related_reading"] += int(not after)
        totals["exact_with_complete_reading"] += int(em and not after)
        totals["questions_with_more_support"] += int(len(after) < len(before))
        totals["additional_supporting_sentences"] += len(before) - len(after)
        if link:
            links.append({"id": row["id"], **link, "missing_before": len(before), "missing_after": len(after)})
    if (totals["complete_in_model_context"] != baseline["support_sentence_coverage"]["final_support"]
            or totals["exact_matches"] != baseline["metrics"]["exact_matches"]):
        raise ValueError("Development scores changed")
    return {"scope": "Supplemental reading after generation on reconstructed development answers.",
            "report_sha256": baseline["report_sha256"], "index_fingerprint": fingerprint,
            "unique_articles": len({link["source_id"] for link in links}),
            "totals": dict(totals), "links": links}


def main():
    report, baseline = verified_generation(ROOT)
    cfg = yaml.safe_load((ROOT / "configs/qdrant.hotpot.yaml").read_bytes())
    with closing(QdrantClient(url=cfg["qdrant"]["url"], timeout=30)) as client:
        service = BeirRetrievalService(BeirIndex(ROOT, client))
        result = check(service, report, baseline)
    write_json(ROOT / "artifacts/beir_related_articles.json", result)
    print(json.dumps(result["totals"], indent=2))


if __name__ == "__main__":
    main()
