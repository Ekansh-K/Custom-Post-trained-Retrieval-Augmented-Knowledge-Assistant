from __future__ import annotations

from pathlib import Path

from posttrain.data.corpus import save_jsonl
from posttrain.generate.prompts import format_rag_prompt


def completion_training_row(example: dict, tokenizer) -> dict:
    """Explicit prompt/completion boundaries for response-only SFT loss."""
    messages = example["messages"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("SFT rows must end with an assistant response")
    kwargs = {"tokenize": False, "enable_thinking": False}
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    if not full.startswith(prompt):
        raise ValueError("Training template is not prefixed by the inference prompt")
    return {"prompt": prompt, "completion": full[len(prompt):]}


def verify_completion_labels(trainer) -> dict:
    """Check the trainer's prepared data and actual collator before GPU training."""
    dataset = trainer.train_dataset
    for index in range(len(dataset)):
        mask = dataset[index].get("completion_mask")
        if mask is None or not any(mask):
            raise ValueError(f"SFT row {index} has no completion targets after preparation")
    features = [dataset[i] for i in range(min(8, len(dataset)))]
    if not features:
        raise ValueError("SFT dataset is empty")
    batch = trainer.data_collator(features)
    labels = batch["labels"].tolist()
    for feature, row in zip(features, labels):
        mask = feature["completion_mask"]
        if any(label != -100 for label, active in zip(row, mask) if not active):
            raise ValueError("SFT collator includes prompt tokens in the loss")
        if not any(label != -100 for label in row):
            raise ValueError("SFT collator removed every completion target")
    return {"checked_rows": len(dataset), "collated_rows": len(features), "completion_only": True}


def to_sft_row(ex: dict) -> dict:
    return {
        "id": ex["id"],
        "messages": [
            {"role": "user", "content": ex["question"]},
            {"role": "assistant", "content": ex["answer"]},
        ],
    }


def filter_eval_ids(examples: list[dict], eval_ids: set[str]) -> list[dict]:
    return [ex for ex in examples if ex["id"] not in eval_ids]


def to_rag_context_row(ex: dict, passages: list[dict]) -> dict:
    """Eval-matched RAG SFT: same prompt as generate, short gold answer, gold+distract packs."""
    return {
        "id": ex["id"],
        "messages": [
            {"role": "user", "content": format_rag_prompt(ex["question"], passages)},
            {"role": "assistant", "content": ex["answer"]},
        ],
    }


def build_sft_jsonl(examples: list[dict], path: str | Path, eval_ids: set[str] | None = None) -> int:
    eval_ids = eval_ids or set()
    rows = [to_sft_row(ex) for ex in filter_eval_ids(examples, eval_ids)]
    save_jsonl(path, rows)
    return len(rows)
