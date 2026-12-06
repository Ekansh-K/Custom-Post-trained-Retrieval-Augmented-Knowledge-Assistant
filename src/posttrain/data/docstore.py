from __future__ import annotations

import json
from pathlib import Path


class JsonlDocStore:
    """Random-access JSONL by doc_id using a byte-offset sidecar."""

    def __init__(self, path: str | Path, offsets: dict[str, int]):
        self.path = Path(path)
        self.offsets = offsets
        self._fh = self.path.open("rb")

    @classmethod
    def build(cls, jsonl_path: str | Path, sidecar: str | Path | None = None) -> JsonlDocStore:
        jsonl_path = Path(jsonl_path)
        sidecar = Path(sidecar) if sidecar is not None else jsonl_path.with_suffix(".offsets.json")
        if sidecar.exists() and sidecar.stat().st_mtime >= jsonl_path.stat().st_mtime:
            with sidecar.open(encoding="utf-8") as f:
                offsets = json.load(f)
            return cls(jsonl_path, offsets)

        offsets: dict[str, int] = {}
        with jsonl_path.open("rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                doc_id = row.get("doc_id") or row.get("title")
                if doc_id:
                    offsets[str(doc_id)] = pos
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with sidecar.open("w", encoding="utf-8") as f:
            json.dump(offsets, f)
        return cls(jsonl_path, offsets)

    def get(self, doc_id: str) -> dict | None:
        pos = self.offsets.get(doc_id)
        if pos is None:
            return None
        self._fh.seek(pos)
        line = self._fh.readline()
        if not line:
            return None
        return json.loads(line)

    def close(self) -> None:
        self._fh.close()
