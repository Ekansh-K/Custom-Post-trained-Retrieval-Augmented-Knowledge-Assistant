#!/usr/bin/env python3
"""Evaluate the frozen development set through an already running loopback API."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from posttrain.eval.generation import evaluate_development

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default="artifacts/generation-development")
    parser.add_argument("--limit", type=int, help="Select a development prefix for a smoke check")
    parser.add_argument("--run-metadata", type=Path, help="JSON with package and adapter preflight identities")
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or url.username or url.password or url.query or url.fragment or url.path not in {"", "/"}):
        parser.error("Use the loopback API origin")

    def api(path, body=None):
        request = urllib.request.Request(args.base_url.rstrip("/") + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)

    metadata = json.loads(args.run_metadata.read_bytes()) if args.run_metadata else None
    report = evaluate_development(api, project_root=ROOT, output_dir=ROOT / args.output,
                                 limit=args.limit, run_metadata=metadata)
    print(json.dumps({"complete": report["complete"], "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
