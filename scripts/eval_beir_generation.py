#!/usr/bin/env python3
"""Exchange question-only search packets with the original two-GPU Kaggle runtime."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.data.beir_hotpot import DEV_SHA256
from posttrain.eval.beir import development, evaluation_suffix, open_retrieval
from posttrain.eval.beir_extraction import read_inputs
from posttrain.eval.beir_round import CONFIG_SHA256, restore_answer
from posttrain.eval.metrics import exact_match, token_f1
from posttrain.generate.service import ADAPTER_SHA256, MODEL, POLICY, SETTINGS
from posttrain.retrieve.snapshot import digest, write_json


def extraction_files():
    modules = {
        "api": "schemas",
        "data": "hotpot",
        "eval": "beir_extraction beir_round metrics",
        "generate": "run service",
        "retrieve": "bm25 embedding qdrant service snapshot",
        "rl": "diagnose env_upgrade gated_eval_runner repair reward search_format search_reward trajectory upgraded_eval_runner",
    }
    source = ROOT / "src/posttrain"
    files = [source / "__init__.py", ROOT / "scripts/run_beir_extraction.py"]
    for group, names in modules.items():
        files.extend(source / group / f"{name}.py" for name in ["__init__", *names.split()])
    return files


def package_extraction(root):
    directory, fingerprint, rows = read_inputs(root)
    packet = {"identity": {"model": MODEL, "adapter_sha256": ADAPTER_SHA256, "adapter_config_sha256": CONFIG_SHA256,
                           "policy": POLICY, "settings": SETTINGS}, "rows": rows}
    if digest(packet) != fingerprint:
        raise ValueError("Unexpected extraction packet fields")
    return package(packet, directory / "portable", extraction=True)


def package(packet, folder, *, extraction=False):
    if extraction:
        files = extraction_files()
        name = "beir-extraction"
    else:
        files = sorted((ROOT / "src/posttrain").rglob("*.py"))
        files.append(ROOT / "configs/generation.hotpot.yaml")
        name = "beir-round"
    packages = []
    for component in ("qdrant", "api", "generation"):
        for line in (ROOT / f"requirements-{component}.txt").read_text().splitlines():
            if line.strip() and not line.startswith(("#", "-r", "torch==", "pyarrow==", "orjson==")):
                packages.append(line.strip())
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        def add(name, data):
            z.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), data,
                       compress_type=zipfile.ZIP_DEFLATED)
        for path in files:
            add(path.relative_to(ROOT).as_posix(), path.read_bytes())
        if extraction:
            add("configs/generation.hotpot.yaml", json.dumps({
                "enabled": True, "model": MODEL, "policy": POLICY, "adapter_file_sha256": ADAPTER_SHA256,
                "adapter_inputs": "/kaggle/input"}))
            add("artifacts/beir_extraction_check.json", json.dumps({
                "input": "packet.json", "packet_sha256": digest(packet), "checked": len(packet["rows"])}))
        add("packet.json", json.dumps(packet, ensure_ascii=False).encode())
    payload = archive.getvalue()
    sha = hashlib.sha256(payload).hexdigest()
    encoded = base64.b64encode(payload).decode()
    lines = "\n".join(repr(encoded[i:i+120]) for i in range(0, len(encoded), 120))
    code = f'''# Private BEIR development run. Attach the original Gated V2 output and select two T4 GPUs.
import base64, hashlib, io, os, subprocess, sys, zipfile
from pathlib import Path
sha = "{sha}"
data = base64.b64decode(
{lines}
)
if hashlib.sha256(data).hexdigest() != sha:
    raise ValueError("BEIR package checksum mismatch")
extraction = {extraction!r}
scripted = extraction and "--scripted" in sys.argv[1:]
work = Path.cwd() if scripted else Path("/kaggle/working")
root = work / ("beir-extraction-" + sha[:16] if extraction else "beir-runtime")
root.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(data)) as z:
    z.extractall(root)
if not scripted:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *{list(dict.fromkeys(packages))!r}])
env = dict(os.environ, USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false",
           HF_HUB_DISABLE_XET="1", PYTHONPATH=str(root / "src"))
if extraction:
    args = sys.argv[1:] if scripted else ["--qwen"]
    if not scripted:
        for checkpoint in sorted(Path("/kaggle/input").rglob("qwen.json")):
            args.extend(["--resume-from", str(checkpoint)])
    command = [str(root / "scripts/run_beir_extraction.py"), *args]
else:
    command = ["-m", "posttrain.eval.beir_round", sha]
subprocess.check_call([sys.executable, "-u", *command], cwd=work if scripted else root, env=env)
'''
    compile(code, name, "exec")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.py").write_text(code, encoding="utf8")
    write_json(folder / f"{name}.ipynb", {"cells": [{"cell_type": "code", "execution_count": None,
        "metadata": {}, "outputs": [], "source": code.splitlines(True), "id": sha[:12]}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5})
    if extraction:
        summary = {"packet_sha256": digest(packet), "package_sha256": sha, "prompts": len(packet["rows"])}
        write_json(folder / "manifest.json", summary)
        print(f"Prepared {folder} for {len(packet['rows'])} prompts. SHA256 {sha}")
        return summary
    write_json(folder / "input.json", {"packet": packet, "package_sha256": sha})
    print(f"Prepared {folder} for {len(packet['rows'])} questions. SHA256 {sha}")


def validate_round(saved, report):
    packet = saved["packet"]
    if (report["packet_sha256"] != digest(packet) or report["package_sha256"] != saved["package_sha256"]
            or report["adapter_sha256"] != ADAPTER_SHA256 or report["adapter_config_sha256"] != CONFIG_SHA256
            or len(report["runtime"]["cuda_devices"]) < 2
            or [r["id"] for r in report["results"]] != [r["id"] for r in packet["rows"]]):
        raise ValueError("Incorrect packet, runtime or question order")
    answers, pending = {}, []
    for row, result in zip(packet["rows"], report["results"], strict=True):
        if "requested" in result:
            query = result["requested"]
            if not isinstance(query, str) or not query.strip() or query in row["followups"] or "response" in result:
                raise ValueError("Invalid pending search")
            pending.append((row, query))
        else:
            answers[row["id"]] = restore_answer(row, result, packet["identity"])
    return answers, pending


def summarize(dev, answers, identity, runs):
    rows = []
    for q in dev:
        response = answers[q["id"]]
        rows.append({"id": q["id"], "question": q["question"], "gold": q["answer"], "response": response,
                     "em": exact_match(response["answer"], q["answer"]),
                     "f1": token_f1(response["answer"], q["answer"])})
    n = len(rows)
    matches = sum(r["em"] for r in rows)
    metrics = {"exact_matches": matches, "em": matches/n, "mean_f1": sum(r["f1"] for r in rows)/n,
               "abstentions": sum(a["abstained"] for a in answers.values()),
               "followup_searches": sum(len(a["search_queries"]) for a in answers.values()),
               "questions_with_followups": sum(bool(a["search_queries"]) for a in answers.values()),
               "verified_sources": sum(len(a["passages"]) for a in answers.values())}
    return {"scope": "full BEIR, reconstructed development, staged Qdrant retrieval and Kaggle generation",
            "dev_sha256": DEV_SHA256, "completed_questions": n, "complete": True, "identity": identity,
            "model": MODEL, "policy": POLICY, "adapter_sha256": ADAPTER_SHA256,
            "adapter_config_sha256": CONFIG_SHA256, "runs": runs, "metrics": metrics, "results": rows,
            "reserved_final_test_executed": False, "historical_experiment_reproduced": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--result", type=Path, help="Saved beir-round.json from the next Kaggle round")
    mode.add_argument("--package-extraction", action="store_true", help="Package the verified final extractor inputs")
    parser.add_argument("--rerank-candidates", type=int, choices=(20, 40), default=20)
    parser.add_argument("--passages", type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    if args.package_extraction:
        package_extraction(ROOT)
        return
    suffix = evaluation_suffix(args.rerank_candidates, args.passages)
    dev = development(ROOT)
    initial = json.loads((ROOT / f"data/indexes/beir_hotpot_v1/development/initial{suffix}.json").read_bytes())
    report = initial["report"]
    if (report["rows_sha256"] != digest(initial["rows"]) or report["identity"]["dev_sha256"] != DEV_SHA256
            or report["identity"]["retrieval"]["rerank_candidates"] != args.rerank_candidates
            or report["identity"]["retrieval"]["passages_returned"] != args.passages
            or any(len(r["passages"]) != args.passages for r in initial["rows"])
            or report != json.loads((ROOT / f"artifacts/beir_retrieval_development{suffix}.json").read_bytes())
            or digest(report["identity"]) != report["fingerprint"]
            or [(r["id"], r["question"]) for r in initial["rows"]] != [(q["id"], q["question"].strip()) for q in dev]):
        raise ValueError("Initial retrieval results do not match the frozen development run")
    identity = {"index_fingerprint": report["identity"]["retrieval"]["index_fingerprint"],
                "pipeline_fingerprint": digest(report["identity"]["retrieval"]),
                "initial_sha256": report["rows_sha256"]}
    folder = ROOT / "scratch/full-beir/rounds" / report["rows_sha256"][:16]
    rows = [{"id": r["id"], "question": r["question"], "initial": r["passages"], "followups": {}}
            for r in initial["rows"]]
    runs, answers = [], {}
    incoming = json.loads(args.result.read_bytes()) if args.result else None
    while rows:
        stage = folder / str(len(runs) + 1)
        packet = {"identity": identity, "rows": rows}
        if not (stage / "input.json").exists():
            if incoming:
                raise ValueError("No matching prepared round")
            package(packet, stage)
            return
        saved = json.loads((stage / "input.json").read_bytes())
        if saved["packet"] != packet:
            raise ValueError("Changed input for saved round")
        result_path = stage / "result.json"
        result = json.loads(result_path.read_bytes()) if result_path.exists() else incoming
        if not result:
            print("Awaiting Kaggle output for", stage)
            return
        done, pending = validate_round(saved, result)
        if result == incoming:
            incoming = None
        if not result_path.exists():
            write_json(result_path, result)
        runs.append({**{k: v for k, v in result.items() if k != "results"},
                     "answers": len(done), "pending": len(pending), "result_sha256": digest(result)})
        answers.update(done)
        print(f"Verified {len(answers)} answers. Pending searches: {len(pending)}", flush=True)
        rows = []
        if pending:
            path = stage / "followups.json"
            if not path.exists():
                with open_retrieval(ROOT, rerank_candidates=args.rerank_candidates,
                                    passages_returned=args.passages) as index:
                    if index.identity != report["identity"]["retrieval"]:
                        raise ValueError("Full retrieval configuration changed")
                    for row, query in pending:
                        titles, _, _ = index.dense(index.encode(query))
                        docs = index.hybrid(row["question"], query, titles, initial=False)["passages"]
                        rows.append({**row, "followups": {**row["followups"], query: docs}})
                        print(f"Retrieved {len(rows)} / {len(pending)}", flush=True)
                    index.verify_evidence([p for row in rows for docs in row["followups"].values() for p in docs])
                write_json(path, {"rows": rows, "checksum": digest(rows)})
            cached = json.loads(path.read_bytes())
            rows = cached["rows"]
            if cached["checksum"] != digest(rows) or len(rows) != len(pending):
                raise ValueError("Invalid saved follow-ups")
    summary = summarize(dev, answers, identity, runs)
    write_json(ROOT / f"artifacts/beir_generation_development{suffix}.json", summary)
    print(json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
