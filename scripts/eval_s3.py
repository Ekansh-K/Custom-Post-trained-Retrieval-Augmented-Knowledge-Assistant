#!/usr/bin/env python3
"""Stage 3 eval: RAFT adapter, frozen hybrid, ##Answer: extract."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

from posttrain.eval.protocol import MAX_NEW_TOKENS, PROMPT_STYLE, RETRIEVERS

script = Path(__file__).with_name("eval_s0.py")
sys.argv = [
    str(script),
    "--adapter",
    "artifacts/s3_raft",
    "--report",
    "artifacts/s3_report.md",
    "--retrievers",
    RETRIEVERS,
    "--prompt-style",
    PROMPT_STYLE,
    "--max-new-tokens",
    str(MAX_NEW_TOKENS),
    *sys.argv[1:],
]
runpy.run_path(str(script), run_name="__main__")

s1 = json.loads(Path("artifacts/s1_metrics.json").read_text(encoding="utf-8"))
s3 = json.loads(Path("artifacts/s3_metrics.json").read_text(encoding="utf-8"))
s1h = s1["hybrid"]
s3h = s3["hybrid"]
em_ok = s3h["em"] > s1h["em"]
f1_ok = s3h["f1"] > s1h["f1"] and s3h["em"] >= s1h["em"] - 0.01
gate = "PASS" if (em_ok or f1_ok) else "FAIL"
lines = [
    "# Stage 3 RAFT SFT",
    "",
    "4-bit Qwen/Qwen3.5-9B plus LoRA adapter artifacts/s3_raft continued from artifacts/s1_sft.",
    f"Frozen hybrid index data/indexes/hotpot. Same 300 eval ids. Fair protocol: prompt {PROMPT_STYLE}, max_new_tokens {MAX_NEW_TOKENS}.",
    "Published S3 EM 0.4467 used raft prompt and 512 tokens; that mixed format with checkpoint.",
    "",
    "| vs S1 | S1 | S3 |",
    "| --- | --- | --- |",
    f"| hybrid EM | {s1h['em']:.4f} | {s3h['em']:.4f} |",
    f"| hybrid F1 | {s1h['f1']:.4f} | {s3h['f1']:.4f} |",
    f"| hybrid Recall@10 | {s1h['recall@10']:.4f} | {s3h['recall@10']:.4f} |",
    f"| closed-book EM | {s1['closed_book']['em']:.4f} | {s3['closed_book']['em']:.4f} |",
    "",
    f"Gate: S3 hybrid EM > S1 or (F1 higher and EM within 1 point). **{gate}**.",
    "",
]
if gate == "FAIL":
    lines.append(
        "Keep artifacts/s1_sft as the generator for later stages. "
        "Do not delete artifacts/s3_raft. Do not start Stage 4 on this adapter."
    )
    lines.append("")
if abs(s3h["recall@10"] - s1h["recall@10"]) > 1e-6:
    lines.append(
        "WARNING: Recall@10 moved. Stage 3 must use data/indexes/hotpot, not hotpot_s2."
    )
    lines.append("")
old = Path("artifacts/s3_report.md").read_text(encoding="utf-8")
Path("artifacts/s3_report.md").write_text("\n".join(lines) + old, encoding="utf-8")
print(json.dumps({"gate": gate, "s3_em": s3h["em"], "s1_em": s1h["em"]}))
