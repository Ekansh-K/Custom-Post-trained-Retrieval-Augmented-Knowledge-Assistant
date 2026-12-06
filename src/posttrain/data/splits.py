import json
import random
from collections import defaultdict
from pathlib import Path


def load_id_set(*paths: str | Path) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("eval_ids") or raw.get("ids") or raw.get("test_ids") or []
        ids.update(str(x) for x in raw)
    return ids


def sample_heldout_ids(
    examples: list[dict],
    n_items: int,
    exclude: set[str],
    seed: int,
) -> list[str]:
    """Draw n_items validation ids that are not in exclude. Stratify like sample_eval_ids."""
    rng = random.Random(seed)
    groups: dict[tuple, list[str]] = defaultdict(list)
    for ex in examples:
        eid = ex["id"]
        if eid in exclude:
            continue
        groups[(ex["type"], ex["level"])].append(eid)

    pool = [ex for ex in examples if ex["id"] not in exclude]
    total = len(pool)
    selected: list[str] = []
    remainder: list[str] = []
    for key in groups:
        ids = list(groups[key])
        rng.shuffle(ids)
        n_take = (n_items * len(ids)) // total if total else 0
        selected.extend(ids[:n_take])
        remainder.extend(ids[n_take:])

    need = n_items - len(selected)
    if need > 0:
        rng.shuffle(remainder)
        selected.extend(remainder[:need])
    return selected[:n_items]


def sample_eval_ids(
    examples: list[dict], n_items: int, n_citation: int, seed: int
) -> dict:
    rng = random.Random(seed)
    groups: dict[tuple, list[str]] = defaultdict(list)
    for ex in examples:
        groups[(ex["type"], ex["level"])].append(ex["id"])

    total = len(examples)
    selected: list[str] = []
    remainder: list[str] = []

    for key in groups:
        ids = list(groups[key])
        rng.shuffle(ids)
        n_take = (n_items * len(ids)) // total
        selected.extend(ids[:n_take])
        remainder.extend(ids[n_take:])

    need = n_items - len(selected)
    if need > 0:
        rng.shuffle(remainder)
        selected.extend(remainder[:need])

    citation_ids = rng.sample(selected, n_citation)
    return {"eval_ids": selected, "citation_ids": citation_ids}
