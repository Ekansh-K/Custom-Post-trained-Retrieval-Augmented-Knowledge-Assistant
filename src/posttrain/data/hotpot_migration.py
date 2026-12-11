"""Reconstruct a separate development snapshot from a pinned public training split."""
from __future__ import annotations

from collections.abc import Callable, Iterable

from posttrain.data.hotpot import parse_example
from posttrain.retrieve.snapshot import corpus_digest, digest, validate_docs

DATASET_ID = "hotpotqa/hotpot_qa"
DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
TRAIN_FILES = [f"distractor/train-{i:05d}-of-00002.parquet" for i in range(2)]


def reconstruct(rows: Callable[[], Iterable[dict]], *, corpus_size: int = 20855,
                dev_size: int = 256, excluded_ids=()) -> dict:
    """Select source-order questions, then fill first-seen passages to the target size.

    Reject candidate questions whose context conflicts with an already selected
    question. This preserves every selected question's original support sentences.
    Other repeated titles retain their first selected text, and conflicts are counted.
    """
    if dev_size < 1 or corpus_size < 1:
        raise ValueError("Snapshot sizes must be positive")
    excluded = set(excluded_ids)
    dev, by_title, seen_ids = [], {}, set()
    skipped_conflicts = 0
    for raw in rows():
        if raw["id"] in excluded or raw["id"] in seen_ids:
            continue
        seen_ids.add(raw["id"])
        ex = parse_example(raw)
        local = {}
        conflict = False
        for p in ex["paragraphs"]:
            previous = local.get(p["title"], by_title.get(p["title"]))
            if previous is not None and previous["text"] != p["text"]:
                conflict = True
                break
            local[p["title"]] = p
        if conflict:
            skipped_conflicts += 1
            continue
        for fact in ex["supporting_facts"]:
            p = local.get(fact["title"])
            if p is None or not 0 <= fact["sent_id"] < len(p["sentences"]):
                raise ValueError(f"Invalid support annotation in {ex['id']}")
        if len(set(by_title) | set(local)) > corpus_size:
            raise ValueError("Corpus size cannot hold the selected development contexts")
        by_title.update(local)
        dev.append(ex)
        if len(dev) == dev_size:
            break
    if len(dev) != dev_size:
        raise ValueError("Not enough eligible development questions")
    fill_conflicts = 0
    if len(by_title) < corpus_size:
        for raw in rows():
            if raw["id"] in excluded:
                continue
            for p in parse_example(raw)["paragraphs"]:
                if p["title"] in by_title:
                    fill_conflicts += by_title[p["title"]]["text"] != p["text"]
                else:
                    by_title[p["title"]] = p
                if len(by_title) == corpus_size:
                    break
            if len(by_title) == corpus_size:
                break
    if len(by_title) != corpus_size:
        raise ValueError("Not enough unique source passages")
    corpus = [{"doc_id": title, "title": title, "text": p["text"]}
              for title, p in by_title.items()]
    validate_docs(corpus)
    manifest = {
        "schema_version": 1, "baseline_kind": "reconstructed_public_train_v1",
        "historical_baseline_reproduced": False,
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "source_files": TRAIN_FILES, "selection": "source-order, support-safe contexts, first-seen fill",
        "corpus_count": len(corpus), "dev_count": len(dev),
        "corpus_sha256": corpus_digest(corpus), "dev_sha256": digest(dev),
        "dev_ids_sha256": digest([e["id"] for e in dev]),
        "excluded_ids_sha256": digest(sorted(excluded)),
        "skipped_dev_context_conflicts": skipped_conflicts,
        "fill_context_conflicts_kept_first": fill_conflicts,
        "limitation": "Historical 256-dev bundle and training exclusion list are unavailable. "
                      "This snapshot supports backend comparison, not historical answer-score reproduction.",
    }
    return {"corpus": corpus, "dev": dev, "manifest": manifest}
