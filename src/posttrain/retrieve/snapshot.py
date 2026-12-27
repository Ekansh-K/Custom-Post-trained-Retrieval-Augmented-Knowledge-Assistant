"""Content identities for the immutable HotpotQA migration artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def corpus_digest(docs: list[dict]) -> str:
    return digest([{k: doc[k] for k in ("title", "text")} for doc in docs])


def validate_docs(docs: list[dict]) -> None:
    if not docs:
        raise ValueError("Corpus is empty")
    titles = [d["title"] for d in docs]
    ids = [d.get("doc_id", d["title"]) for d in docs]
    if len(set(titles)) != len(titles) or len(set(ids)) != len(ids):
        raise ValueError("This HotpotQA backend requires unique titles and document IDs")
    if any(not isinstance(d["title"], str) or not d["title"].strip()
           or not isinstance(d["text"], str) or not d["text"].strip() for d in docs):
        raise ValueError("Document title and text must be nonempty strings")
    if any(i != t for i, t in zip(ids, titles)):
        raise ValueError("The existing title-based HotpotQA pipeline requires doc_id == title")
