#!/usr/bin/env python3
"""Continue Stage 1 LoRA with RAFT QLoRA. Import unsloth before transformers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import unsloth  # noqa: F401
from peft import PeftModel
from unsloth import FastLanguageModel

from posttrain.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raft-config", default="configs/raft.yaml")
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    args = parser.parse_args()

    cfg = load_config(args.raft_config)
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    max_seq = int(cfg["max_seq_len"])
    s1 = Path(cfg["s1_adapter"])
    if not (s1 / "adapter_config.json").exists():
        raise SystemExit(f"missing Stage 1 adapter at {s1}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id,
        max_seq_length=max_seq,
        load_in_4bit=True,
    )
    if not isinstance(model, PeftModel):
        model = PeftModel.from_pretrained(model, str(s1), is_trainable=True)
    else:
        model.load_adapter(str(s1), adapter_name="s3", is_trainable=True)
        model.set_adapter("s3")
    print(f"loaded trainable adapter {s1}", flush=True)

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    ds = load_dataset("json", data_files=cfg["data"], split="train")

    from posttrain.sft.dataset import completion_training_row, verify_completion_labels

    ds = ds.map(lambda example: completion_training_row(example, tokenizer),
                remove_columns=ds.column_names)

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer if not hasattr(tokenizer, "tokenizer") else tokenizer.tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(out),
            per_device_train_batch_size=int(cfg["batch_size"]),
            gradient_accumulation_steps=int(cfg["grad_accum"]),
            learning_rate=float(cfg["lr"]),
            num_train_epochs=float(cfg["epochs"]),
            max_steps=int(cfg["max_steps"]),
            logging_steps=10,
            save_strategy="no",
            bf16=True,
            max_length=max_seq,
            completion_only_loss=True,
        ),
    )
    print(json.dumps(verify_completion_labels(trainer)), flush=True)
    trainer.train()
    model.save_pretrained(str(out))
    inner = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    inner.save_pretrained(str(out))
    print(json.dumps({
        "output_dir": str(out),
        "model_id": model_id,
        "s1_adapter": str(s1),
    }))


if __name__ == "__main__":
    main()
