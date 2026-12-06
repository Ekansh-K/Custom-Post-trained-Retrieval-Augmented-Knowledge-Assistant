"""Recompute pilot outcomes and trajectory invariants from retained artifacts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from posttrain.eval.metrics import exact_match, paired_bootstrap_delta
from posttrain.rl.repair import fingerprint
from posttrain.rl.search_reward import search_reward
from posttrain.rl.trajectory import group_advantages


def prediction_summary(rows: list[dict]) -> dict:
    return {"n": len(rows), "correct": sum(r["em"] for r in rows),
        "searched": sum(bool(r["queries"]) for r in rows),
        "correct_with_search": sum(bool(r["queries"]) and bool(r["em"]) for r in rows),
        "stop_reasons": dict(Counter(r["trajectory"]["stop_reason"] for r in rows))}


def inspect(directory: str | Path, *, expected_source_hash: str | None = None) -> dict:
    root = Path(directory)
    if (root / "hotpot-results").exists():
        root = root / "hotpot-results"
    manifest = json.loads((root / "manifest.json").read_text())
    cfg = manifest["config"]
    if expected_source_hash and cfg.get("source_hash") != expected_source_hash:
        raise ValueError("Output source hash differs from the submitted source")
    data = json.loads((root / "data.json").read_text())
    if fingerprint(data["train"] + data["dev"]) != data["data_hash"]:
        raise ValueError("Frozen data content hash does not match")
    train = {r["id"]: r for r in data["train"]}
    dev = {r["id"]: r for r in data["dev"]}
    if train.keys() & dev.keys():
        raise ValueError("Training IDs overlap evaluation")
    reserved = set(data.get("reserved_audit_ids", []))
    if (train.keys() | dev.keys()) & reserved:
        raise ValueError("Reserved audit IDs overlap development or training")
    if (train.keys() | dev.keys()) & set(data.get("excluded_ids", [])):
        raise ValueError("Frozen data overlaps excluded experiment IDs")
    modes = {}
    for mode in cfg["modes"]:
        arm = root / mode
        groups = [json.loads(line) for line in (arm / "groups.jsonl").read_text().splitlines()]
        updates, trained_searches, outcome_updates, generated_tokens = 0, 0, 0, 0
        correct_search_episodes, total_search_calls, correct_trained_search_episodes = 0, 0, 0
        for group in groups:
            if any(len(group[key]) != cfg["num_generations"] for key in ["episodes", "rewards", "advantages"]):
                raise ValueError("Incomplete rollout group")
            if group["id"] not in train or group["gold"] != train[group["id"]]["answer"]:
                raise ValueError("Group is not from the frozen training split")
            rewards = []
            for ep in group["episodes"]:
                ids, mask = ep["input_ids"], ep["action_mask"]
                if len(ids) != len(mask) or not ids or mask[0] != 0:
                    raise ValueError("Invalid action mask")
                expected = [0] * len(ids)
                for turn in ep["turns"]:
                    if not 0 < turn["start"] < turn["end"] <= len(ids):
                        raise ValueError("Invalid sampled token span")
                    expected[turn["start"]:turn["end"]] = [1] * (turn["end"] - turn["start"])
                if mask != expected:
                    raise ValueError("Loss mask omits actions or includes observations")
                generated_tokens += sum(mask)
                total_search_calls += len(ep["queries"])
                correct_search_episodes += int(bool(ep["queries"]) and exact_match(ep["final_answer"], group["gold"]))
                rewards.append(search_reward(ep["final_answer"], group["gold"], ep["malformed"],
                               format_penalty=cfg.get("format_penalty", 0.2)))
            if rewards != group["rewards"]:
                raise ValueError("Recorded rewards differ from recomputed rewards")
            if any(abs(a-b) > 1e-7 for a,b in zip(group_advantages(rewards), group["advantages"])):
                raise ValueError("Recorded advantages differ from recomputed advantages")
            if "update" in group:
                if any(len(group[key]) != cfg["num_generations"] for key in ["old_logprobs", "reference_logprobs"]):
                    raise ValueError("Missing policy probabilities")
                updates += 1
                ems = [exact_match(ep["final_answer"], group["gold"]) for ep in group["episodes"]]
                outcome_updates += int(max(ems) > min(ems))
                if max(rewards) == min(rewards) or not math.isfinite(group["grad_norm"]) or group["grad_norm"] <= 0:
                    raise ValueError("Update has no usable outcome signal or gradient")
                for ep, old, ref in zip(group["episodes"], group["old_logprobs"], group["reference_logprobs"]):
                    if len(old) != sum(ep["action_mask"]) or len(old) != len(ref):
                        raise ValueError("Probabilities do not cover all sampled actions")
                    if not all(math.isfinite(v) for v in old + ref):
                        raise ValueError("Non-finite sampled-token probability")
                    trained_searches += len(ep["queries"])
                    correct_trained_search_episodes += int(bool(ep["queries"]) and exact_match(ep["final_answer"], group["gold"]))
        predictions = {}
        names = ["baseline", "after", "reload"]
        if cfg.get("sft_control_steps", 0):
            names.append("sft_control/after")
        for name in names:
            rows = json.loads((arm / (name + ".json")).read_text())
            if [r["id"] for r in rows] != list(dev):
                raise ValueError("Evaluation IDs or ordering changed")
            for row in rows:
                if row["gold"] != dev[row["id"]]["answer"] or row["em"] != exact_match(row["prediction"], row["gold"]):
                    raise ValueError("Evaluation labels or scores changed")
            predictions[name] = rows
        if [r["trajectory"]["input_ids"] for r in predictions["after"]] != [
                r["trajectory"]["input_ids"] for r in predictions["reload"]]:
            raise ValueError("Reloaded deterministic trajectories differ")
        result = json.loads((arm / "result.json").read_text())
        if updates != result["updates"]:
            raise ValueError("Update count differs from the raw group log")
        modes[mode] = {"updates": updates, "attempts": len(groups),
            "updates_with_mixed_em": outcome_updates, "format_only_updates": updates - outcome_updates,
            "generated_training_tokens": generated_tokens, "total_search_calls": total_search_calls,
            "correct_search_episodes": correct_search_episodes,
            "correct_trained_search_episodes": correct_trained_search_episodes,
            "trained_search_calls": trained_searches,
            "search_learning_exercised": mode == "search" and trained_searches > 0,
            "baseline_em": sum(r["em"] for r in predictions["baseline"]) / len(dev),
            "after_em": sum(r["em"] for r in predictions["after"]) / len(dev),
            "paired_em": paired_bootstrap_delta([r["em"] for r in predictions["baseline"]],
                                                [r["em"] for r in predictions["after"]]),
            "same_reload_outputs": True, "reported_exact_tensor_reload": result["exact_reload"],
            "reported_adapter_changed": result["adapter_changed"],
            "evaluations": {name: prediction_summary(rows) for name, rows in predictions.items()},
            "gained": sum(not a["em"] and bool(b["em"]) for a, b in zip(predictions["baseline"], predictions["after"])),
            "lost": sum(bool(a["em"]) and not b["em"] for a, b in zip(predictions["baseline"], predictions["after"]))}
        if cfg.get("warmstart_steps", 0):
            from transformers import AutoTokenizer
            from safetensors.torch import load_file
            import torch
            from posttrain.rl.repair import make_environment
            from posttrain.rl.trajectory import supervised_search_trace

            tok = AutoTokenizer.from_pretrained(arm / "adapter", local_files_only=True)
            retrieve, _ = make_environment(data, cfg, tok)
            packs = json.loads((arm / "evidence_packs.json").read_text())
            demonstrations = json.loads((arm / "supervised_traces.json").read_text())
            for item in demonstrations:
                if item["id"] not in train:
                    raise ValueError("Supervised demonstration is outside training data")
                trace = supervised_search_trace(tok, train[item["id"]], packs[item["id"]], retrieve, cfg)
                if trace is None or trace.to_dict() != item["trajectory"]:
                    raise ValueError("Supervised evidence or token history does not verify")
            before = json.loads((arm / "before_warmstart.json").read_text())
            if [r["id"] for r in before] != list(dev):
                raise ValueError("Supervision baseline changed evaluation IDs")
            warm = load_file(arm / "warmstart_adapter/adapter_model.safetensors")
            final = load_file(arm / "adapter/adapter_model.safetensors")
            if set(warm) != set(final):
                raise ValueError("Supervised and RL adapters use different parameter sets")
            changed = any(not torch.equal(warm[k], final[k]) for k in warm)
            if changed != result["adapter_changed"]:
                raise ValueError("Adapter-change flag differs from saved tensors")
            modes[mode].update(verified_supervised_traces=len(demonstrations),
                verified_adapter_changed_from_warmstart=changed,
                before_warmstart_em=sum(exact_match(r["prediction"], dev[r["id"]]["answer"]) for r in before) / len(dev))
            if cfg.get("sft_control_steps", 0):
                control_dir = arm / "sft_control"
                if json.loads((control_dir / "supervised_traces.json").read_text()) != demonstrations:
                    raise ValueError("Supervised control uses different demonstrations")
                control = json.loads((control_dir / "result.json").read_text())
                if control["initial_adapter_hash"] != result["initial_adapter_hash"]:
                    raise ValueError("Supervised control reports a different starting adapter")
                if control["steps"] != cfg["sft_control_steps"]:
                    raise ValueError("Supervised control ran the wrong number of steps")
                control_weights = load_file(control_dir / "warmstart_adapter/adapter_model.safetensors")
                if set(control_weights) != set(warm) or not any(not torch.equal(warm[k], control_weights[k]) for k in warm):
                    raise ValueError("Supervised control weights are missing or unchanged")
                scores = [r["em"] for r in predictions["sft_control/after"]]
                modes[mode]["sft_control"] = {"steps": control["steps"],
                    "after_em": sum(scores) / len(scores),
                    "paired_vs_baseline": paired_bootstrap_delta([r["em"] for r in predictions["baseline"]], scores),
                    "rl_minus_sft": paired_bootstrap_delta(scores, [r["em"] for r in predictions["after"]]),
                    "compute_matched": False, "verified_adapter_changed": True}
    return {"source_hash": cfg.get("source_hash"), "data_hash": data["data_hash"],
        "modes": modes, "reserved_audit_rows": len(reserved),
        "performance_claim": False, "final_test_loaded": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--expected-source-hash")
    args = parser.parse_args()
    print(json.dumps(inspect(args.directory, expected_source_hash=args.expected_source_hash), indent=2))


if __name__ == "__main__":
    main()
