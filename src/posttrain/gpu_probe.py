"""GPU VRAM fit probe for generator models (SFT + GRPO)."""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

# Approximate parameter counts in billions for ranking.
PARAM_BILLIONS: dict[str, float] = {
    "Qwen/Qwen3.5-27B": 27.0,
    "Qwen/Qwen3.5-9B": 9.0,
    "Qwen/Qwen3.5-4B": 4.0,
    "Qwen/Qwen3.5-2B": 2.0,
}

# Lower is preferred on equal param count (newer Qwen3.5 family first).
TIE_BREAK_RANK: dict[str, int] = {
    "Qwen/Qwen3.5-9B": 0,
    "Qwen/Qwen3.5-4B": 1,
    "Qwen/Qwen3.5-2B": 2,
    "Qwen/Qwen3.5-27B": 3,
}

# Probe order: modern Qwen3.5 only. 27B is SFT-load optional.
PROBE_ORDER: list[str] = [
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-27B",
]

# Models probed for load/SFT peaks only (skip GRPO).
SFT_ONLY_MODELS: set[str] = {
    "Qwen/Qwen3.5-27B",
}

LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def choose_default(runs: list[dict], vram_cap_gb: float = 42.0) -> str:
    """Pick largest param-count model with status ok and GRPO peak under cap.

    Tie-break prefers newer family (Qwen3.5 over older). If 9B GRPO fits, it wins.
    """
    candidates = [
        r
        for r in runs
        if r.get("status") == "ok"
        and r.get("grpo_peak_gb") is not None
        and r["grpo_peak_gb"] < vram_cap_gb
    ]
    if not candidates:
        raise RuntimeError("no model survived GRPO probe")

    def sort_key(r: dict) -> tuple[float, int, int]:
        mid = r["model_id"]
        params = PARAM_BILLIONS.get(mid, _infer_param_billions(mid))
        tie = TIE_BREAK_RANK.get(mid, 100)
        # Prefer explicit Qwen3.5 ids over unknown/legacy families on equal params.
        family = 0 if "Qwen3.5" in mid else 1
        return (-params, family, tie)

    return sorted(candidates, key=sort_key)[0]["model_id"]


def _infer_param_billions(model_id: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)[Bb]", model_id)
    return float(m.group(1)) if m else 0.0


def _bytes_to_gb(n: int | float) -> float:
    return round(float(n) / (1024**3), 3)


def _gpu_info() -> tuple[str, float]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    # e.g. "NVIDIA RTX A6000, 49140"
    name, mem_mib = [p.strip() for p in out.split(",", 1)]
    return name, round(float(mem_mib) / 1024.0, 3)


def _empty_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _peak_gb() -> float:
    import torch

    return _bytes_to_gb(torch.cuda.max_memory_allocated())


def _dummy_text(seq_len: int) -> str:
    # Roughly 1 token ~ 4 chars for English filler.
    unit = "The quick brown fox jumps over the lazy dog. "
    need = max(seq_len * 4, 256)
    return (unit * ((need // len(unit)) + 1))[:need]


def _apply_lora(model: Any, max_seq_length: int, r: int = 16) -> Any:
    from unsloth import FastLanguageModel

    return FastLanguageModel.get_peft_model(
        model,
        r=r,
        target_modules=LORA_TARGETS,
        lora_alpha=r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        max_seq_length=max_seq_length,
    )


def _run_dummy_sft(model: Any, tokenizer: Any, seq_len: int, steps: int = 5) -> float:
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    torch.cuda.reset_peak_memory_stats()
    text = _dummy_text(seq_len)
    ds = Dataset.from_dict({"text": [text] * max(steps, 2)})

    args = SFTConfig(
        output_dir="/tmp/posttrain_probe_sft",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=steps,
        logging_steps=1,
        learning_rate=2e-4,
        optim="adamw_8bit",
        report_to="none",
        seed=3407,
        max_length=seq_len,
        dataset_text_field="text",
        packing=False,
        dataloader_num_workers=0,
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=args,
    )
    trainer.train()
    return _peak_gb()


def _run_dummy_grpo(
    model: Any,
    tokenizer: Any,
    seq_len: int,
    group_size: int,
    max_new_tokens: int = 128,
    *,
    use_vllm: bool = True,
) -> float:
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    torch.cuda.reset_peak_memory_stats()
    prompts = [
        "Answer briefly: What is 2+2?",
        "Answer briefly: Name one planet in the solar system.",
    ]
    ds = Dataset.from_dict({"prompt": prompts})

    def length_reward(completions, **kwargs):
        rewards = []
        for c in completions:
            if isinstance(c, list) and c and isinstance(c[0], dict):
                text = c[0].get("content", "")
            else:
                text = str(c)
            rewards.append(float(len(text)))
        return rewards

    max_prompt_length = min(256, seq_len // 4)
    max_completion_length = min(max_new_tokens, seq_len - max_prompt_length)

    args = GRPOConfig(
        output_dir="/tmp/posttrain_probe_grpo",
        learning_rate=5e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        num_generations=group_size,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        max_steps=2,
        logging_steps=1,
        report_to="none",
        seed=3407,
        use_vllm=use_vllm,
        optim="adamw_8bit",
        dataloader_num_workers=0,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[length_reward],
        args=args,
        train_dataset=ds,
    )
    trainer.train()
    return _peak_gb()

def _release(*objs: Any) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    _empty_cuda()


def _load_model(
    model_id: str,
    max_seq_length: int,
    *,
    load_in_4bit: bool = True,
    fast_inference: bool = False,
) -> tuple[Any, Any]:
    from unsloth import FastLanguageModel

    kwargs: dict[str, Any] = {
        "model_name": model_id,
        "max_seq_length": max_seq_length,
        "dtype": None,
        "load_in_4bit": load_in_4bit,
    }
    if fast_inference:
        kwargs["fast_inference"] = True
        kwargs["gpu_memory_utilization"] = 0.4
        kwargs["max_lora_rank"] = 16
    model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    return model, tokenizer


def _maybe_disable_thinking(tokenizer: Any) -> None:
    # Best-effort for Qwen3 chat templates that support enable_thinking.
    if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
        # No hard failure if the template ignores the flag at call sites.
        pass


def probe_one_model(
    model_id: str,
    *,
    seq_len: int = 2048,
    group_size: int = 4,
    also_sft_4096: bool = True,
    sft_only: bool = False,
) -> dict[str, Any]:
    """Probe one model for 4bit load, SFT, and (unless sft_only) GRPO peak VRAM."""
    import torch

    result: dict[str, Any] = {
        "model_id": model_id,
        "load_4bit_gb": None,
        "sft_peak_gb": None,
        "sft_peak_gb_4096": None,
        "grpo_peak_gb": None,
        "status": "ok",
        "error": None,
        "seq_len": seq_len,
    }

    model = None
    tokenizer = None
    try:
        _empty_cuda()
        model, tokenizer = _load_model(model_id, seq_len, load_in_4bit=True, fast_inference=False)
        _maybe_disable_thinking(tokenizer)
        result["load_4bit_gb"] = _peak_gb()

        model = _apply_lora(model, seq_len, r=16)
        result["sft_peak_gb"] = _run_dummy_sft(model, tokenizer, seq_len, steps=5)

        if also_sft_4096 and seq_len < 4096:
            try:
                _release(model, tokenizer)
                model, tokenizer = _load_model(
                    model_id, 4096, load_in_4bit=True, fast_inference=False
                )
                model = _apply_lora(model, 4096, r=16)
                result["sft_peak_gb_4096"] = _run_dummy_sft(model, tokenizer, 4096, steps=5)
            except torch.cuda.OutOfMemoryError:
                result["sft_peak_gb_4096"] = None
                result["sft_4096_status"] = "oom"
            finally:
                _release(model, tokenizer)
                model, tokenizer = None, None
        else:
            _release(model, tokenizer)
            model, tokenizer = None, None

        if sft_only:
            result["status"] = "ok"
            result["grpo_skipped"] = True
            return result

        # GRPO path: Qwen3.5 docs say disable fast vLLM; try Unsloth inference first.
        os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
        _empty_cuda()
        grpo_ok = False
        last_err: Exception | None = None
        # Prefer non-vLLM for Qwen3.5 (VLM + transformers pin conflict with vLLM).
        try_order = (False, True) if "Qwen3.5" in model_id else (True, False)
        for use_fast in try_order:
            try:
                _release(model, tokenizer)
                model, tokenizer = _load_model(
                    model_id,
                    seq_len,
                    load_in_4bit=True,
                    fast_inference=use_fast,
                )
                _maybe_disable_thinking(tokenizer)
                model = _apply_lora(model, seq_len, r=16)
                result["grpo_peak_gb"] = _run_dummy_grpo(
                    model,
                    tokenizer,
                    seq_len,
                    group_size=group_size,
                    max_new_tokens=128,
                    use_vllm=use_fast,
                )
                result["grpo_backend"] = "vllm" if use_fast else "transformers"
                grpo_ok = True
                break
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:  # noqa: BLE001 - try alternate GRPO backend once
                last_err = e
                print(f"  GRPO attempt fast_inference={use_fast} failed: {type(e).__name__}: {e}")
                continue
        if not grpo_ok:
            raise last_err if last_err else RuntimeError("GRPO probe failed")
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError as e:
        result["status"] = "oom"
        result["error"] = f"OutOfMemoryError: {e}"
    except Exception as e:  # noqa: BLE001 - probe must continue across models
        # Treat unexpected failures as soft errors; caller may still choose others.
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        _release(model, tokenizer)

    return result

def models_to_probe(cfg: dict) -> list[str]:
    """Ordered unique model ids: user probe list, then any config extras."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add(mid: str | None) -> None:
        if mid and mid not in seen:
            seen.add(mid)
            ordered.append(mid)

    for mid in PROBE_ORDER:
        add(mid)
    for key in ("default_generator", "alternate_generator", "fallback_generator"):
        add(cfg.get(key))
    for mid in cfg.get("experimental_generators") or []:
        add(mid)
    return ordered


def run_probe(
    config_path: str | Path = "configs/models.yaml",
    out_path: str | Path = "artifacts/gpu_fit.json",
    *,
    also_sft_4096: bool = True,
) -> dict[str, Any]:
    """Run the full GPU probe and write artifacts/gpu_fit.json."""
    from posttrain.config import load_config

    cfg = load_config(config_path)
    seq_len = int(cfg.get("max_seq_grpo_probe", 2048))
    group_size = int(cfg.get("grpo_group_size", 4))

    gpu_name, vram_total_gb = _gpu_info()
    model_ids = models_to_probe(cfg)

    runs: list[dict[str, Any]] = []
    oom_params: float | None = None

    print(f"GPU: {gpu_name} ({vram_total_gb} GiB)")
    print(f"Probing {len(model_ids)} models at seq={seq_len}, group={group_size}")

    for mid in model_ids:
        params = PARAM_BILLIONS.get(mid, _infer_param_billions(mid))
        sft_only = mid in SFT_ONLY_MODELS
        if oom_params is not None and params > oom_params and not sft_only:
            print(f"SKIP {mid} (larger than prior GRPO OOM at {oom_params}B)")
            runs.append(
                {
                    "model_id": mid,
                    "load_4bit_gb": None,
                    "sft_peak_gb": None,
                    "grpo_peak_gb": None,
                    "status": "skipped_larger",
                    "error": f"skipped: larger than prior GRPO OOM ({oom_params}B)",
                }
            )
            continue

        print(f"\n=== PROBE {mid} ===" + (" (SFT-only)" if sft_only else ""))
        run = probe_one_model(
            mid,
            seq_len=seq_len,
            group_size=group_size,
            also_sft_4096=also_sft_4096 and not sft_only,
            sft_only=sft_only,
        )

        # If 4B-class GRPO OOMs at 2048, retry once at 1024 for that model.
        if (
            not sft_only
            and run.get("status") == "oom"
            and seq_len >= 2048
            and params <= 4.0
            and "4B" in mid
        ):
            print(f"RETRY {mid} at seq=1024 after OOM")
            run = probe_one_model(
                mid,
                seq_len=1024,
                group_size=group_size,
                also_sft_4096=False,
            )
            run["retried_seq_len"] = 1024

        print(
            f"  status={run['status']} load={run.get('load_4bit_gb')} "
            f"sft={run.get('sft_peak_gb')} grpo={run.get('grpo_peak_gb')}"
        )
        if run.get("error"):
            print(f"  error={run['error']}")
        runs.append(run)

        if (
            not sft_only
            and run.get("status") == "oom"
            and run.get("grpo_peak_gb") is None
        ):
            # Mark param floor for skipping remaining larger GRPO candidates.
            oom_params = params if oom_params is None else min(oom_params, params)

    try:
        chosen: str | None = choose_default(runs)
        unproven = False
    except RuntimeError:
        # Do not invent a default without a measured GRPO peak.
        chosen = None
        unproven = True
        print("WARNING: no GRPO survivor; chosen_default=null (unproven)")

    artifact = {
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "runs": runs,
        "chosen_default": chosen,
        "vram_cap_gb": 42.0,
        "seq_len_probe": seq_len,
        "grpo_group_size": group_size,
    }
    if unproven:
        artifact["chosen_default_unproven"] = True

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"\nWrote {out}")
    print(f"chosen_default={chosen}")
    for r in runs:
        print(
            f"  {r['model_id']}: status={r.get('status')} "
            f"load={r.get('load_4bit_gb')} sft={r.get('sft_peak_gb')} "
            f"sft4k={r.get('sft_peak_gb_4096')} grpo={r.get('grpo_peak_gb')}"
        )
    return artifact
