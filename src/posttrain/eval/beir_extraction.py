"""Build, check and resume development runs of the final answer extractor."""
from collections import Counter
from contextlib import contextmanager
from itertools import combinations
import json

from filelock import FileLock
import yaml

from posttrain.eval.beir_round import CONFIG_SHA256, find_adapter
from posttrain.eval.metrics import exact_match, paired_disagreement, token_f1
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS, load_generation_service
from posttrain.retrieve.snapshot import digest, file_digest, validate_docs, write_json
from posttrain.rl.gated_eval_runner import extract_answer_single_turn
from posttrain.rl.trajectory import sample_turn

TRIALS = ("initial_20_5", "initial_40_5")


def build_inputs(inventory, candidates):
    """Keep the trial mapping and all scoring fields outside the model input."""
    rows, seen, assignments = [], set(), set()
    for item in inventory["pending"]:
        qid, signature = item["id"], item["prompt_sha256"]
        trials = [name for name in item["trials"] if name in TRIALS]
        if not trials:
            continue
        if (qid, signature) in seen:
            raise ValueError("Duplicate pending prompt")
        seen.add((qid, signature))
        first = None
        for trial in trials:
            pair = (qid, trial)
            if pair in assignments or pair not in candidates:
                raise ValueError("Duplicate or missing trial input")
            assignments.add(pair)
            if first is None:
                first = candidates[pair]
            if candidates[pair] != first or digest(candidates[pair][1]) != signature:
                raise ValueError("Pending prompt differs from replay")
        question, key = first
        rows.append({"id": qid, "prompt_sha256": signature, "question": question,
                     "passages": [{"title": title, "text": text} for title, text in key[1]]})
    counts = Counter(name for _, name in assignments)
    if any(counts[name] != inventory["trials"][name]["needs_generation"] for name in TRIALS):
        raise ValueError("Incomplete pending trial mapping")
    return rows


def validate_input(row):
    docs = row["passages"]
    if (set(row) != {"id", "prompt_sha256", "question", "passages"}
            or any(set(p) != {"title", "text"} for p in docs) or len(docs) > SETTINGS["max_passages"]):
        raise ValueError("Unexpected extraction input fields or passage count")
    validate_docs(docs)


def extract_row(row, tokenizer, model=None):
    validate_input(row)
    ordered = [(p["title"], p["text"]) for p in row["passages"]]
    size = None

    def checked_turn(model, tok, prefix, budget, *, sample):
        nonlocal size
        # A second turn may include the search-limit notice. Only the initial prefix is in the inventory.
        if size is None:
            if sample or budget != SETTINGS["extractor_tokens"] or digest((prefix, ordered)) != row["prompt_sha256"]:
                raise ValueError("Extractor prompt or answer budget changed")
            size = len(prefix)
        if model is not None:
            return sample_turn(model, tok, prefix, budget, sample=sample)
        answer = "<answer>checked</answer>"
        return tok.encode(answer, add_special_tokens=False), answer, "stop"

    result = extract_answer_single_turn(model, tokenizer, row["question"], row["passages"],
                                        max_context=SETTINGS["max_context"],
                                        max_new_tokens=SETTINGS["extractor_tokens"], turn_fn=checked_turn)
    if size is None:
        raise ValueError("Extractor did not process the prompt")
    return result, size


def dry_run(rows, tokenizer):
    """Check the exact prefix passed to generation without loading the model."""
    sizes = []
    for row in rows:
        result, size = extract_row(row, tokenizer)
        if result.final_answer != "checked" or result.stop_reason != "answer":
            raise ValueError("Scripted extraction failed")
        sizes.append(size)
    return {"checked": len(sizes), "total_tokens": sum(sizes), "longest_prompt": max(sizes, default=0)}


def read_inputs(root):
    check = json.loads((root / "artifacts/beir_extraction_check.json").read_bytes())
    path = root / check["input"]
    packet = json.loads(path.read_bytes())
    identity = {"model": MODEL, "adapter_sha256": ADAPTER_SHA256, "adapter_config_sha256": CONFIG_SHA256,
                "policy": POLICY, "settings": SETTINGS}
    if digest(packet) != check["packet_sha256"] or packet["identity"] != identity:
        raise ValueError("Extraction packet or model identity changed")
    rows = packet["rows"]
    keys = {(r["id"], r["prompt_sha256"]) for r in rows}
    if len(rows) != check["checked"] or len(keys) != len(rows):
        raise ValueError("Missing or duplicate extraction inputs")
    for row in rows:
        validate_input(row)
    return path.parent, check["packet_sha256"], rows


def read_progress(path, packet_sha, rows, mode):
    state = json.loads(path.read_bytes())
    if not isinstance(state, dict) or set(state) != {"mode", "packet_sha256", "results", "results_sha256"}:
        raise ValueError("Unexpected checkpoint fields")
    results = state["results"]
    if (state["packet_sha256"] != packet_sha or state["mode"] != mode
            or not isinstance(results, list) or len(results) > len(rows) or digest(results) != state["results_sha256"]):
        raise ValueError("Checkpoint does not match the packet, mode or saved results")
    for item, row in zip(results, rows):
        if (not isinstance(item, dict) or set(item) != {"id", "prompt_sha256", "answer", "stop_reason"}
                or item["id"] != row["id"] or item["prompt_sha256"] != row["prompt_sha256"]
                or not isinstance(item["answer"], str) or not item["stop_reason"]):
            raise ValueError("Checkpoint results do not match input order")
        if item["stop_reason"] not in ("answer", "answer_after_limit"):
            if item["stop_reason"] not in ("completion_limit", "context_limit", "malformed", "search_limit") or item["answer"]:
                raise ValueError("Unexpected extractor stop reason or answer")
    if mode == "qwen" and results and all(r["answer"] == "checked" and r["stop_reason"] == "answer" for r in results):
        raise ValueError("Scripted extraction results cannot be used for Qwen")
    return results


def save_progress(output, mode, packet_sha, results):
    write_json(output, {"mode": mode, "packet_sha256": packet_sha,
                        "results_sha256": digest(results), "results": results})


def score_extraction(root, dev, runs, inventory, inputs, matches):
    """Score only complete fixed-follow-up trials against the same development questions."""
    artifacts = root / "artifacts"
    check = json.loads((artifacts / "beir_extraction_check.json").read_bytes())
    if (digest(inventory) != check["inventory_sha256"]
            or inventory != json.loads((artifacts / "beir_prompt_reuse.json").read_bytes())):
        raise ValueError("Prompt inventory differs from the verified replay")
    directory, packet_sha, rows = read_inputs(root)
    if build_inputs(inventory, inputs) != rows:
        raise ValueError("Extraction packet differs from the reconstructed prompts")
    pending = {(r["id"], r["prompt_sha256"]) for r in rows}
    keys = {pair: (pair[0], digest(value[1])) for pair, value in inputs.items()}
    expected = {(q["id"], trial) for q in dev for trial in TRIALS}
    if (set(keys) != expected or len(expected) != len(dev) * len(TRIALS)
            or pending & matches.keys() or pending | matches.keys() != set(keys.values())):
        raise ValueError("Incomplete or conflicting prompt assignments")
    reused = {trial: sum(keys[q["id"], trial] in matches for q in dev) for trial in TRIALS}
    if any(reused[t] != inventory["trials"][t]["matched"] for t in TRIALS):
        raise ValueError("Saved answer counts differ from the replay")
    path = directory / "qwen.json"
    results = read_progress(path, packet_sha, rows, "qwen") if path.exists() else []
    status = {"questions": len(dev), "reused": reused, "completed": len(results), "remaining": len(rows) - len(results)}
    if status["remaining"]:
        return status

    fresh = {(r["id"], r["prompt_sha256"]): r for r in results}
    if set(fresh) != pending or len(fresh) != len(results):
        raise ValueError("Qwen answers do not cover the pending prompts exactly once")
    records, metrics, paired = paired_scores(dev, runs, keys, matches, fresh)
    summary = {**status, "metrics": metrics, "paired": paired}
    write_json(artifacts / "beir_extraction_scores.json", {
        "scope": "Replayed final answers on development questions with fixed default follow-ups. "
                 "Saved run indices start at zero. A null index denotes a new extraction.",
        "packet_sha256": packet_sha, "results_sha256": digest(results), "inventory_sha256": digest(inventory),
        "runs": inventory["runs"], **summary, "records": records})
    return summary


def paired_scores(dev, runs, keys, matches, fresh):
    records = []
    for gold, *saved in zip(dev, *runs, strict=True):
        qid, reference = gold["id"], gold["answer"]
        if any(r["id"] != qid or r["gold"] != reference or r["response"]["question"] != gold["question"].strip()
               or r["em"] != exact_match(r["response"]["answer"], reference) for r in saved):
            raise ValueError("Saved answers differ from the development records")
        predictions = {"default": {"answer": saved[0]["response"]["answer"], "saved_run": 0}}
        for trial in TRIALS:
            key = keys[qid, trial]
            source = matches.get(key)
            row = fresh[key] if source is None else saved[source]["response"]
            predictions[trial] = {"prompt_sha256": key[1], "saved_run": source, "answer": row["answer"],
                                  "stop_reason": row["stop_reason"]}
        for prediction in predictions.values():
            prediction["em"] = exact_match(prediction["answer"], reference)
            prediction["f1"] = token_f1(prediction["answer"], reference)
        records.append({"id": qid, "reference": reference, "predictions": predictions})

    names = ("default", *TRIALS)
    exact = {name: [r["predictions"][name]["em"] for r in records] for name in names}
    metrics = {}
    for name in names:
        values = [r["predictions"][name] for r in records]
        metrics[name] = {"exact_matches": sum(exact[name]), "em": sum(exact[name]) / len(dev),
                         "mean_f1": sum(v["f1"] for v in values) / len(dev),
                         "empty_answers": sum(not v["answer"].strip() for v in values)}
    paired = [{"a": a, "b": b, **paired_disagreement(exact[a], exact[b])} for a, b in combinations(names, 2)]
    return records, metrics, paired


@contextmanager
def extraction_runtime(root, scripted):
    if scripted:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL["model_id"], revision=MODEL["revision"], local_files_only=True)
        yield tokenizer, None
        return
    config = root / "configs/generation.hotpot.yaml"
    cfg = yaml.safe_load(config.read_bytes())
    if "adapter_inputs" in cfg:
        cfg["adapter_dir"] = str(find_adapter(root / cfg.pop("adapter_inputs")))
        config = root / "configs/generation.kaggle.yaml"
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    adapter = root / cfg["adapter_dir"]
    if file_digest(adapter / "adapter_config.json") != CONFIG_SHA256:
        raise ValueError("Adapter configuration differs from the verified run")
    service = load_generation_service(config, None, project_root=root)
    try:
        status = service.status()
        if not status["ready"]:
            raise RuntimeError(status["blockers"])
        service.model.enable_adapter_layers()
        yield service.tokenizer, service.model
    finally:
        service.close()


def run_extraction(root, *, scripted, limit=None, resume_from=(), import_only=False):
    """A valid checkpoint is a contiguous prefix of this exact input packet."""
    if limit is not None and limit < 1:
        raise ValueError("Expected a positive limit")
    if import_only and (not resume_from or limit is not None):
        raise ValueError("Import requires a checkpoint and no generation limit")
    directory, packet_sha, rows = read_inputs(root)
    mode = "scripted" if scripted else "qwen"
    output = directory / f"{mode}.json"
    with FileLock(str(output) + ".lock", timeout=0):
        results = read_progress(output, packet_sha, rows, mode) if output.exists() else []
        local_count = len(results)
        # Validate every overlap before committing anything, even when an earlier file was longer.
        for path in resume_from:
            incoming = read_progress(path, packet_sha, rows, mode)
            shared = min(len(results), len(incoming))
            if results[:shared] != incoming[:shared]:
                raise ValueError(f"Conflicting checkpoint results in {path}")
            if len(incoming) > len(results):
                results = incoming
        start = len(results)
        if start > local_count:
            save_progress(output, mode, packet_sha, results)
        todo = [] if import_only else rows[start:][:limit]
        if todo:
            with extraction_runtime(root, scripted) as (tokenizer, model):
                for row in todo:
                    result, _ = extract_row(row, tokenizer, model)
                    results.append({"id": row["id"], "prompt_sha256": row["prompt_sha256"],
                                    "answer": result.final_answer, "stop_reason": result.stop_reason})
                    save_progress(output, mode, packet_sha, results)
        return {"mode": mode, "previous": start, "imported": start - local_count, "processed": len(results) - start,
                "remaining": len(rows) - len(results), "output": str(output.relative_to(root))}
