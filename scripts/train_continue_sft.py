#!/usr/bin/env python3
"""Continue an existing LoRA with SFT. Import unsloth first."""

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
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpu-fit", default="artifacts/gpu_fit.json")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.adapter:
        cfg["adapter"] = args.adapter
    if args.data:
        cfg["data"] = args.data
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    model_id = json.loads(Path(args.gpu_fit).read_text(encoding="utf-8"))["chosen_default"]
    max_seq = int(cfg["max_seq_len"])
    adapter = Path(cfg["adapter"])
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"missing adapter at {adapter}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id,
        max_seq_length=max_seq,
        load_in_4bit=True,
    )
    if not isinstance(model, PeftModel):
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    else:
        model.load_adapter(str(adapter), adapter_name="cont", is_trainable=True)
        model.set_adapter("cont")
    print(f"loaded trainable adapter {adapter}", flush=True)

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
    print(json.dumps({"output_dir": str(out), "adapter": str(adapter), "data": cfg["data"]}))


if __name__ == "__main__":
    main()
