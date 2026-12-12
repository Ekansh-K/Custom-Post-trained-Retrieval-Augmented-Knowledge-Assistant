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
    parser.add_argument("--config", default="configs/qdrant.hotpot.yaml")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--generation-config", help="Enable the original Qwen policy only after its asset and GPU checks pass")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    generation_path = ROOT / args.generation_config if args.generation_config else None
    uvicorn.run(create_app(ROOT / args.config, generation_config_path=generation_path), host="127.0.0.1", port=args.port,
                workers=1, limit_concurrency=16, timeout_keep_alive=5)


if __name__ == "__main__":
    main()
