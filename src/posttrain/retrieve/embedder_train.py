from __future__ import annotations

import random
from pathlib import Path


def split_by_query(
    rows: list[dict],
    dev_frac: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    queries = list(dict.fromkeys(r.get("query") or "" for r in rows if r.get("query")))
    rng = random.Random(seed)
    rng.shuffle(queries)
    n_dev = max(1, int(len(queries) * dev_frac)) if queries else 0
    if n_dev >= len(queries) and len(queries) > 1:
        n_dev = len(queries) - 1
    dev_q = set(queries[:n_dev])
    train, dev = [], []
    for row in rows:
        (dev if row.get("query") in dev_q else train).append(row)
    return train, dev


def mnrl_texts(rows: list[dict], use_hard_neg: bool = True) -> list[list[str]]:
    """(query, gold[, hard_neg]). Extra texts after the positive are hard negatives for MNRL."""
    seen: set[tuple[str, ...]] = set()
    examples: list[list[str]] = []
    for row in rows:
        query = row.get("query") or ""
        pos = row.get("gold_text") or ""
        neg = row.get("neg_text") or ""
        if not query or not pos:
            continue
        texts = [query, pos]
        if use_hard_neg and neg:
            texts.append(neg)
        key = tuple(texts)
        if key in seen:
            continue
        seen.add(key)
        examples.append(texts)
    return examples


def train_triplet_embedder(
    rows: list[dict],
    base_id: str,
    out_dir: str | Path,
    epochs: int = 1,
    batch_size: int = 128,
    lr: float = 2e-5,
    max_seq_len: int = 256,
    mini_batch_size: int = 16,
    use_hard_neg: bool = True,
    dev_frac: float = 0.1,
    seed: int = 42,
) -> Path:
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, dev_rows = split_by_query(rows, dev_frac=dev_frac, seed=seed)
    texts = mnrl_texts(train_rows, use_hard_neg=use_hard_neg)
    if not texts:
        raise ValueError("no pair rows to train")
    n_with_neg = sum(1 for t in texts if len(t) >= 3)
    print(
        {
            "n_train_rows": len(train_rows),
            "n_dev_queries": len({r.get("query") for r in dev_rows}),
            "n_examples": len(texts),
            "n_with_hard_neg": n_with_neg,
            "batch_size": batch_size,
            "mini_batch_size": mini_batch_size,
        },
        flush=True,
    )
    model = SentenceTransformer(base_id)
    model.max_seq_length = max_seq_len
    examples = [InputExample(texts=t) for t in texts]
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    try:
        loss = losses.CachedMultipleNegativesRankingLoss(
            model, mini_batch_size=mini_batch_size
        )
    except TypeError:
        loss = losses.MultipleNegativesRankingLoss(model)
    warmup = max(1, int(0.1 * len(loader) * epochs))
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=epochs,
        warmup_steps=warmup,
        optimizer_params={"lr": lr},
        show_progress_bar=True,
    )
    model.save(str(out_dir))
    (out_dir / "dev_queries.txt").write_text(
        "\n".join(sorted({r.get("query") or "" for r in dev_rows if r.get("query")}))
        + "\n",
        encoding="utf-8",
    )
    return out_dir
