#!/usr/bin/env python3
"""Continue S1 LoRA with single-shot GRPO. Import unsloth first."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import unsloth  # noqa: F401
from peft import PeftModel
from unsloth import FastLanguageModel

from posttrain.config import load_config
from posttrain.rl.reward import em_reward
from posttrain.generate.run import _render_prompt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpo-config", default="configs/grpo.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    args = parser.parse_args()
    cfg = load_config(args.grpo_config)
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    s1 = Path(cfg["s1_adapter"])
    if not (s1 / "adapter_config.json").exists():
        raise SystemExit(f"missing Stage 1 adapter at {s1}")

    load_kw = dict(model_name=model_id, max_seq_length=int(cfg["max_seq_len"]), load_in_4bit=True)
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kw, offload_embedding=False)
    except TypeError:
        model, tokenizer = FastLanguageModel.from_pretrained(**load_kw)
    if not isinstance(model, PeftModel):
        model = PeftModel.from_pretrained(model, str(s1), is_trainable=True)
    else:
        model.load_adapter(str(s1), adapter_name="s4", is_trainable=True)
        model.set_adapter("s4")
    print(f"loaded trainable adapter {s1}", flush=True)
    try:
        import torch

        emb = model.get_input_embeddings()
        if next(emb.parameters()).device.type != "cuda" and torch.cuda.is_available():
            emb.to("cuda")
            print("moved input embeddings to cuda", flush=True)
    except Exception:
        pass

    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer

    ds = load_dataset("json", data_files=cfg["data"], split="train")
    inner = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    # Render explicitly before TRL sees the prompt, matching evaluation's mode.
    def render_row(row):
        messages = row["prompt"]
        if not isinstance(messages, list) or len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError("Expected one user message in the GRPO prompt")
        prompt = _render_prompt(tokenizer, inner, messages[0]["content"])
        if len(inner.encode(prompt, add_special_tokens=False)) > int(cfg["max_prompt_length"]):
            raise ValueError("GRPO prompt would be truncated; increase the budget or prepare shorter packs")
        return {"prompt": prompt}

    ds = ds.map(render_row)
    g = int(cfg["num_generations"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    grpo_args = GRPOConfig(
        output_dir=str(out),
        learning_rate=float(cfg["lr"]),
        per_device_train_batch_size=int(cfg["batch_size"]),
        gradient_accumulation_steps=int(cfg["grad_accum"]),
        num_generations=g,
        max_completion_length=int(cfg["max_completion_length"]),
        max_prompt_length=int(cfg["max_prompt_length"]),
        beta=float(cfg["beta"]),
        temperature=float(cfg["temperature"]),
        generation_kwargs={"eos_token_id": inner.eos_token_id, "top_k": 0, "top_p": 1.0},
        max_steps=int(cfg["max_steps"]),
        logging_steps=5,
        bf16=True,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=inner,
        reward_funcs=em_reward,
        args=grpo_args,
        train_dataset=ds,
    )
    trainer.train()
    model.save_pretrained(str(out))
    inner.save_pretrained(str(out))
    print(json.dumps({"output_dir": str(out), "model_id": model_id, "s1_adapter": str(s1), "num_generations": g}))


if __name__ == "__main__":
    main()
