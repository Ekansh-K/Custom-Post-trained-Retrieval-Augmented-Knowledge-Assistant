#!/usr/bin/env python3
"""Stage 4 eval: GRPO adapter, frozen hybrid, short-answer prompt."""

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
    "artifacts/s4_grpo",
    "--report",
    "artifacts/s4_report.md",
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
s4 = json.loads(Path("artifacts/s4_metrics.json").read_text(encoding="utf-8"))
s1h, s4h = s1["hybrid"], s4["hybrid"]
em_ok = s4h["em"] > s1h["em"]
f1_ok = s4h["f1"] > s1h["f1"] and s4h["em"] >= s1h["em"] - 0.01
gate = "PASS" if (em_ok or f1_ok) else "FAIL"
lines = [
    "# Stage 4 single-shot GRPO",
    "",
    "4-bit Qwen/Qwen3.5-9B plus LoRA artifacts/s4_grpo continued from artifacts/s1_sft.",
    f"Frozen hybrid data/indexes/hotpot. Same 300 ids. Prompt {PROMPT_STYLE}, max_new_tokens {MAX_NEW_TOKENS}.",
    "Published S4 EM 0.4733 used 64 tokens; do not compare that number to S1 256-token EM.",
    "",
    "| vs S1 | S1 | S4 |",
    "| --- | --- | --- |",
    f"| hybrid EM | {s1h['em']:.4f} | {s4h['em']:.4f} |",
    f"| hybrid F1 | {s1h['f1']:.4f} | {s4h['f1']:.4f} |",
    f"| hybrid Recall@10 | {s1h['recall@10']:.4f} | {s4h['recall@10']:.4f} |",
    f"| closed-book EM | {s1['closed_book']['em']:.4f} | {s4['closed_book']['em']:.4f} |",
    "",
    f"Gate: S4 hybrid EM > S1 or (F1 higher and EM within 1 point). **{gate}**.",
    "",
]
if gate == "FAIL":
    lines.append("Keep artifacts/s1_sft as the generator for later stages. Do not start Stage 5 on this adapter.")
    lines.append("")
if abs(s4h["recall@10"] - s1h["recall@10"]) > 1e-6:
    lines.append("WARNING: Recall@10 moved. Stage 4 must use data/indexes/hotpot.")
    lines.append("")
old = Path("artifacts/s4_report.md").read_text(encoding="utf-8")
Path("artifacts/s4_report.md").write_text("\n".join(lines) + old, encoding="utf-8")
print(json.dumps({"gate": gate, "s4_em": s4h["em"], "s1_em": s1h["em"]}))
