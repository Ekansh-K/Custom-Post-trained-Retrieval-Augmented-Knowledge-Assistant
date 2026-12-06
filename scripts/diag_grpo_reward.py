#!/usr/bin/env python3
"""Dump raw GRPO-style completions, extract, stop, reward, group variance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import unsloth  # noqa: F401
except Exception:
    pass

from posttrain.data.corpus import load_jsonl
from posttrain.eval.metrics import exact_match
from posttrain.generate.run import extract_final_answer, generate_n_answers, load_generator
from posttrain.rl.reward import em_reward, group_has_variance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default="artifacts/s1_sft")
    parser.add_argument("--data", default="data/s4/hotpot_grpo.jsonl")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--g", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--out", default="artifacts/grpo_diag.json")
    args = parser.parse_args()

    rows = load_jsonl(args.data)[: args.n]
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    model, tokenizer = load_generator(model_id, adapter=args.adapter)

    groups = []
    n_mixed = 0
    for row in rows:
        prompt = row["prompt"]
        if isinstance(prompt, list):
            prompt = prompt[0].get("content") or ""
        comps = generate_n_answers(
            model, tokenizer, prompt, n=args.g, temperature=1.0, max_new_tokens=args.max_new_tokens
        )
        gold = row.get("answer") or ""
        extracted = [extract_final_answer(c) for c in comps]
        rewards = em_reward(comps, gold)
        mixed = group_has_variance(rewards)
        n_mixed += int(mixed)
        groups.append(
            {
                "id": row.get("id"),
                "gold": gold,
                "completions": comps,
                "extracted": extracted,
                "rewards": rewards,
                "mixed": mixed,
                "completion_lens": [len(c.split()) for c in comps],
            }
        )
    payload = {
        "n_groups": len(groups),
        "n_mixed": n_mixed,
        "frac_mixed": n_mixed / max(len(groups), 1),
        "groups": groups,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"n_groups": len(groups), "n_mixed": n_mixed, "frac_mixed": payload["frac_mixed"]}))


if __name__ == "__main__":
    main()
