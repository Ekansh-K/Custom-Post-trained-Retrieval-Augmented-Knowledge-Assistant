#!/usr/bin/env python3
"""Run the existing BM25 + Qdrant + RRF + cross-encoder retrieval pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.retrieve.service import load_retrieval_service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question or follow-up search query")
    parser.add_argument("--question", help="Original question, when the query is a follow-up search")
    parser.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    args = parser.parse_args()
    service = load_retrieval_service(ROOT / args.config, project_root=ROOT)
    try:
        print(json.dumps(service.retrieve(args.query, question=args.question), indent=2))
    finally:
        service.close()


if __name__ == "__main__":
    main()
