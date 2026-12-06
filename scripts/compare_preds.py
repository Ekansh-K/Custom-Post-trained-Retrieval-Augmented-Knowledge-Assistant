#!/usr/bin/env python3
"""Paired EM delta + disagreement counts between two pred jsonl dumps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from posttrain.eval.metrics import paired_bootstrap_delta, paired_disagreement
from posttrain.eval.preds import em_list, load_preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="baseline preds jsonl")
    parser.add_argument("--b", required=True, help="candidate preds jsonl")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    a = {r["id"]: r for r in load_preds(args.a)}
    b = {r["id"]: r for r in load_preds(args.b)}
    ids = [i for i in a if i in b]
    em_a = [int(a[i]["em"]) for i in ids]
    em_b = [int(b[i]["em"]) for i in ids]
    f1_a = [float(a[i].get("f1") or 0) for i in ids]
    f1_b = [float(b[i].get("f1") or 0) for i in ids]
    out = {
        "n": len(ids),
        "em_a": sum(em_a) / max(len(ids), 1),
        "em_b": sum(em_b) / max(len(ids), 1),
        "disagreement": paired_disagreement(em_a, em_b),
        "em_bootstrap": paired_bootstrap_delta(em_a, em_b),
        "f1_bootstrap": paired_bootstrap_delta(f1_a, f1_b),
        "a": args.a,
        "b": args.b,
    }
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
