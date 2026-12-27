#!/usr/bin/env python3
"""Serve the prepared retrieval API on loopback with a single model worker."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import uvicorn
    from posttrain.api.app import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    corpus.add_argument("--full-beir", action="store_true", help="Search the prepared full BEIR HotpotQA index")
    parser.add_argument("--group-initial-by-length", action="store_true",
                        help="Group initial full BEIR batches by length and rescore close rankings in original order")
    parser.add_argument("--port", type=int, default=8000)
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--generation-config", help="Enable the original Qwen policy only after its asset and GPU checks pass")
    runtime.add_argument("--kaggle", action="store_true", help="Connect a private Kaggle Jupyter session from the local UI")
    args = parser.parse_args()
    if args.group_initial_by_length and not args.full_beir:
        parser.error("--group-initial-by-length requires --full-beir")
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    generation_path = ROOT / args.generation_config if args.generation_config else None
    factory = None
    if args.full_beir:
        from posttrain.retrieve.beir_service import load_beir_service
        factory = lambda: load_beir_service(ROOT, group_initial_by_length=args.group_initial_by_length)
    app = create_app(ROOT / args.config, service_factory=factory, generation_config_path=generation_path,
                     kaggle=args.kaggle)
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, limit_concurrency=16, timeout_keep_alive=5)


if __name__ == "__main__":
    main()
