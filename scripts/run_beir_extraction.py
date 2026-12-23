#!/usr/bin/env python3
"""Resume final-answer extraction on the prepared development packet."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.eval.beir_extraction import run_extraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scripted", action="store_true", help="Check prompts with a fixed answer and no model.")
    mode.add_argument("--qwen", action="store_true", help="Use the original Qwen model and verified adapter.")
    parser.add_argument("--limit", type=int, help="Maximum new prompts to process this time.")
    parser.add_argument("--resume-from", type=Path, action="append", default=[],
                        help="Import a compatible checkpoint. Repeat to compare multiple sessions.")
    parser.add_argument("--import-only", action="store_true", help="Validate and import without loading the model.")
    args = parser.parse_args()
    print(json.dumps(run_extraction(ROOT, scripted=args.scripted, limit=args.limit,
                                    resume_from=args.resume_from, import_only=args.import_only), indent=2))


if __name__ == "__main__":
    main()
