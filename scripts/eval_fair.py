#!/usr/bin/env python3
"""Locked-protocol generator eval: RAG prompt, 256 tokens, hybrid + closed-book."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

from posttrain.eval.protocol import MAX_NEW_TOKENS, PROMPT_STYLE, RETRIEVERS


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--tag", required=True, help="artifacts/{tag}_report.md and preds")
    parser.add_argument("--eval-examples", default="data/eval/eval_examples.jsonl")
    parser.add_argument("--prompt-style", default=PROMPT_STYLE, choices=("rag", "raft"))
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args, rest = parser.parse_known_args()

    script = Path(__file__).with_name("eval_s0.py")
    sys.argv = [
        str(script),
        "--adapter",
        args.adapter,
        "--report",
        f"artifacts/{args.tag}_report.md",
        "--retrievers",
        RETRIEVERS,
        "--prompt-style",
        args.prompt_style,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--eval-examples",
        args.eval_examples,
        "--preds-out",
        f"artifacts/{args.tag}_preds.jsonl",
        "--retrieval-out",
        f"artifacts/{args.tag}_retrieval.json",
        *rest,
    ]
    runpy.run_path(str(script), run_name="__main__")
    print(json.dumps({"tag": args.tag, "adapter": args.adapter}))


if __name__ == "__main__":
    main()
