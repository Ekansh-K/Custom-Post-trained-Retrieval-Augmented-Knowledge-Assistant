from __future__ import annotations

import csv
import json
from pathlib import Path


def write_report(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    md_path = path if path.suffix == ".md" else path.with_suffix(".md")
    json_path = path.with_suffix(".json") if path.suffix != ".json" else path
    if md_path.stem.endswith("_report"):
        json_path = md_path.with_name(md_path.stem.replace("_report", "_metrics") + ".json")

    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)

    csv_path = md_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Stage 0 frozen RAG", "", "| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(k, "")) for k in keys) + " |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {row.get("retriever", str(i)): row for i, row in enumerate(rows)}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
