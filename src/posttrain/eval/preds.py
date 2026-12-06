from __future__ import annotations

import json
from pathlib import Path

from posttrain.eval.metrics import exact_match, token_f1


def dump_preds(
    path: str | Path,
    examples: list[dict],
    predictions: dict[str, str],
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ex in examples:
        pred = predictions.get(ex["id"], "")
        gold = ex.get("answer") or ""
        row = {
            "id": ex["id"],
            "gold": gold,
            "pred": pred,
            "em": exact_match(pred, gold),
            "f1": token_f1(pred, gold),
        }
        if extra:
            row.update(extra)
        rows.append(row)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def load_preds(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def em_list(rows: list[dict]) -> list[int]:
    return [int(r.get("em") or 0) for r in rows]
