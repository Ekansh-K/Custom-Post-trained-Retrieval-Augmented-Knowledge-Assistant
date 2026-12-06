"""Build a 100%-unseen 512-question HotpotQA training split, upload to Account 5, and submit RFT/RL pool collection."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SELECTOR = "/home/muthibazz/.agents/skills/kaggle-accounts/scripts/kaggle_account.py"
REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = REPO_ROOT / "scratch/hotpot-repair/qwen35-rft-rl-pool-v1"
DATASET_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"

REQUIRED_SRC_FILES = [
    "src/posttrain/__init__.py",
    "src/posttrain/data/__init__.py",
    "src/posttrain/data/hotpot.py",
    "src/posttrain/eval/__init__.py",
    "src/posttrain/eval/metrics.py",
    "src/posttrain/generate/__init__.py",
    "src/posttrain/generate/prompts.py",
    "src/posttrain/generate/run.py",
    "src/posttrain/retrieve/__init__.py",
    "src/posttrain/retrieve/bm25.py",
    "src/posttrain/rl/__init__.py",
    "src/posttrain/rl/reward.py",
    "src/posttrain/rl/search_format.py",
    "src/posttrain/rl/search_reward.py",
    "src/posttrain/rl/trajectory.py",
    "src/posttrain/rl/repair.py",
    "src/posttrain/rl/diagnose.py",
    "src/posttrain/rl/env_upgrade.py",
    "src/posttrain/rl/upgraded_eval_runner.py",
    "src/posttrain/rl/rft_pool_collector.py",
]

DEPENDENCIES = [
    "transformers==5.3.0",
    "accelerate==1.10.1",
    "bm25s==0.3.11",
    "huggingface-hub==1.5.0",
    "peft==0.18.1",
    "safetensors==0.7.0",
]


def fp(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def collect_all_excluded() -> tuple[set[str], set[str]]:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from posttrain.eval.metrics import normalize_answer

    excluded_ids: set[str] = set()
    excluded_qhashes: set[str] = set()

    # 1. Reserved eval/test/citation IDs
    for name in ("eval_ids.json", "test_ids.json", "citation_ids.json"):
        p = REPO_ROOT / "data/eval" / name
        if p.exists():
            excluded_ids.update(json.loads(p.read_text()))
    eval_jsonl = REPO_ROOT / "data/eval/eval_examples.jsonl"
    if eval_jsonl.exists():
        for line in eval_jsonl.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                excluded_ids.add(row["id"])
                excluded_qhashes.add(fp(normalize_answer(row["question"])))

    # 2. All prior hotpot-repair data.json files (train, dev, excluded_ids, reserved_ids, excluded_question_hashes)
    for dpath in sorted((REPO_ROOT / "scratch/hotpot-repair").glob("*/data.json")):
        if dpath.parent == RUN_DIR:
            continue
        try:
            d = json.loads(dpath.read_text())
        except Exception:
            continue
        for key in ("excluded_ids", "reserved_ids"):
            if isinstance(d.get(key), list):
                excluded_ids.update(d[key])
        if isinstance(d.get("excluded_question_hashes"), list):
            excluded_qhashes.update(d["excluded_question_hashes"])
        for split_key in ("train", "dev", "audit", "fresh_dev"):
            rows = d.get(split_key)
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict) and "id" in r:
                        excluded_ids.add(r["id"])
                        if "question" in r:
                            excluded_qhashes.add(fp(normalize_answer(r["question"])))
    return excluded_ids, excluded_qhashes


def prepare_fresh_training_data(n_questions: int = 512) -> tuple[dict, dict]:
    import os
    os.environ.setdefault("HF_HOME", "/data/TA_Project/cache/huggingface")
    os.environ.setdefault("HF_HUB_CACHE", "/data/TA_Project/cache/huggingface/hub")
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from posttrain.data.hotpot import parse_example
    from posttrain.eval.metrics import normalize_answer

    excluded_ids, excluded_qhashes = collect_all_excluded()
    pq_file = Path(
        hf_hub_download(
            "hotpotqa/hotpot_qa",
            "distractor/train-00000-of-00002.parquet",
            revision=DATASET_REVISION,
            repo_type="dataset",
            local_files_only=True,
        )
    )
    selected: list[dict] = []
    seen_q = set(excluded_qhashes)
    seen_id = set(excluded_ids)
    with pq.ParquetFile(pq_file) as pf:
        for batch in pf.iter_batches(batch_size=512):
            for raw in batch.to_pylist():
                row = parse_example(raw)
                qh = fp(normalize_answer(row["question"]))
                if row["id"] in seen_id or qh in seen_q:
                    continue
                seen_id.add(row["id"])
                seen_q.add(qh)
                selected.append(row)
                if len(selected) >= n_questions:
                    break
            if len(selected) >= n_questions:
                break

    assert len(selected) == n_questions, f"Only found {len(selected)} unseen rows"
    corpus_map: dict[str, dict] = {}
    for row in selected:
        for para in row["paragraphs"]:
            corpus_map.setdefault(
                para["title"],
                {"doc_id": para["title"], "title": para["title"], "text": para["text"]},
            )
    corpus = list(corpus_map.values())
    data = {
        "train": selected,
        "dev": [],
        "corpus": corpus,
        "data_hash": fp(selected),
        "excluded_count": len(excluded_ids),
        "source": {
            "dataset": "hotpotqa/hotpot_qa",
            "revision": DATASET_REVISION,
            "file": "distractor/train-00000-of-00002.parquet",
        },
    }

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, sort_keys=True).encode()
    digest = hashlib.sha256(payload).hexdigest()
    filename = f"rft-rl-pool-{digest[:12]}.json"
    upload_dir = RUN_DIR / "upload"
    upload_dir.mkdir(exist_ok=True)
    (upload_dir / filename).write_bytes(payload)
    dataset_slug = f"ek0998/ta-hotpot-rft-pool-{digest[:12]}"
    (upload_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": dataset_slug,
                "title": "Private Hotpot RFT RL Pool 512",
                "licenses": [{"name": "other"}],
                "description": "512 completely unseen HotpotQA training questions and public paragraphs, disjoint from all prior splits.",
            },
            indent=2,
        )
        + "\n"
    )
    input_record = {
        "dataset": dataset_slug,
        "filename": filename,
        "sha256": digest,
        "bytes": len(payload),
        "account": 5,
        "owner": "ek0998",
        "private": True,
        "train_questions": len(selected),
        "corpus_documents": len(corpus),
    }
    (RUN_DIR / "input_record.json").write_text(json.dumps(input_record, indent=2) + "\n")
    (RUN_DIR / "data.json").write_bytes(payload)
    return data, input_record


def clean_import_check(sources: dict[str, str]) -> None:
    venv_py = REPO_ROOT / "scratch/hotpot-repair/venv/bin/python"
    py = str(venv_py) if venv_py.exists() else sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel, text in sources.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        res = subprocess.run(
            [py, "-c", "import sys; sys.path.insert(0, 'src'); from posttrain.rl.rft_pool_collector import collect_pool; print('CLEAN_IMPORT_OK')"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0 or "CLEAN_IMPORT_OK" not in res.stdout:
            raise RuntimeError(f"Clean import check failed:\n{res.stdout}\n{res.stderr}")


def kaggle_cmd(account: int, *args: str) -> str:
    res = subprocess.run(
        [sys.executable, SELECTOR, "--account", str(account), *args],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Kaggle CLI failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    return res.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--account", type=int, default=5, choices=[3, 5])
    args = parser.parse_args()

    owner = "ekanshgit" if args.account == 3 else "ek0998"
    run_dir = (
        REPO_ROOT / "scratch/hotpot-repair/qwen35-think-rft-collect-v1"
        if args.account == 3
        else RUN_DIR
    )
    kernel_id = (
        "ekanshgit/ta-hotpot-qwen35-think-rft-collect"
        if args.account == 3
        else "ek0998/ta-hotpot-qwen35-rft-rl-pool"
    )
    kernel_title = (
        "TA Hotpot Qwen35 Think RFT Collect"
        if args.account == 3
        else "TA Hotpot Qwen35 RFT RL Pool"
    )

    if (run_dir / "submission.json").exists():
        raise FileExistsError(f"Submission already recorded for {run_dir.name}")

    if (run_dir / "input_record.json").exists():
        input_record = json.loads((run_dir / "input_record.json").read_text())
    elif args.account == 3 and (RUN_DIR / "data.json").exists():
        # Reuse the exact verified 512-question unseen split built for v1
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = (RUN_DIR / "data.json").read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        filename = f"rft-rl-pool-{digest[:12]}.json"
        upload_dir = run_dir / "upload"
        upload_dir.mkdir(exist_ok=True)
        (upload_dir / filename).write_bytes(payload)
        dataset_slug = f"{owner}/ta-hotpot-rft-pool-{digest[:12]}"
        (upload_dir / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "id": dataset_slug,
                    "title": "Private Hotpot Think RFT Pool 512",
                    "licenses": [{"name": "other"}],
                    "description": "512 completely unseen HotpotQA training questions and public paragraphs, disjoint from all prior splits.",
                },
                indent=2,
            )
            + "\n"
        )
        src_rec = json.loads((RUN_DIR / "input_record.json").read_text())
        input_record = {
            **src_rec,
            "dataset": dataset_slug,
            "account": args.account,
            "owner": owner,
        }
        (run_dir / "input_record.json").write_text(json.dumps(input_record, indent=2) + "\n")
    else:
        _, input_record = prepare_fresh_training_data(n_questions=512)

    sources = {rel: (REPO_ROOT / rel).read_text() for rel in REQUIRED_SRC_FILES}
    clean_import_check(sources)

    cfg = {
        "experiment": f"qwen35-rft-rl-pool-acct{args.account}-v1",
        "model": {
            "name": "qwen35-9b",
            "model_id": "Qwen/Qwen3.5-9B",
            "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        },
        "dense_model_id": "BAAI/bge-small-en-v1.5",
        "dense_batch_size": 128,
        "reranker": {
            "model_id": "BAAI/bge-reranker-v2-m3",
            "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        },
        "reranker_batch_size": 8,
        "reranker_max_length": 512,
        "dependencies": DEPENDENCIES,
        "max_memory": {"0": "10GiB", "1": "12GiB"},
        "passage_tokens": 256,
        "max_observation_tokens": 768,
        "max_context": 4096,
        "max_new_tokens": 256,
        "max_searches": 2,
        "k": 3,
        "pool_k": 20,
        "bm25_pool_k": 60,
        "dense_pool_k": 60,
        "prompt_mode": "explicit_think_2shot",
        "sampled_questions": 160 if args.account == 3 else 192,
        "sample_failures_first": args.account == 3,
        "group_size": 4,
        "temperature": 0.8,
        "top_p": 0.95,
        "seed": 42,
        "max_seconds": 13500,
    }
    source_hash = fp({"sources": sources, "config": cfg, "input": input_record})
    cfg["source_hash"] = source_hash

    script = (
        "import os, sys, subprocess, json, hashlib, traceback\n"
        "from pathlib import Path\n"
        "os.environ.update(USE_TF='0', USE_FLAX='0', JAX_PLATFORMS='cpu', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true')\n"
        f"CONFIG = {cfg!r}\n"
        f"SOURCES = {sources!r}\n"
        f"INPUT = {input_record!r}\n"
        """
root = Path('/kaggle/working/pool-code')
for name, text in SOURCES.items():
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
try:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependencies']])
    matches = list(Path('/kaggle/input').rglob(INPUT['filename']))
    if len(matches) != 1:
        raise ValueError(f"Expected 1 canonical JSON input, found {len(matches)}")
    payload = matches[0].read_bytes()
    if hashlib.sha256(payload).hexdigest() != INPUT['sha256']:
        raise ValueError('Canonical JSON checksum mismatch')
    output = Path('/kaggle/working/pool-results')
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / 'src'))
    from posttrain.rl.rft_pool_collector import collect_pool
    collect_pool(CONFIG, json.loads(payload), str(output))
except Exception as error:
    Path('/kaggle/working/failure.json').write_text(
        json.dumps({'type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()}, indent=2)
    )
    raise
"""
    )
    compile(script, "hotpot_rft_pool.py", "exec")
    assert len(script.encode()) < 1_000_000

    build_dir = run_dir / "build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "hotpot_rft_pool.py").write_text(script)
    metadata = {
        "id": kernel_id,
        "title": kernel_title,
        "code_file": "hotpot_rft_pool.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [input_record["dataset"]],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (build_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (build_dir / "source_record.json").write_text(
        json.dumps({"source_hash": source_hash, "bytes": len(script.encode()), "config": cfg, "input": input_record}, indent=2) + "\n"
    )
    print(json.dumps({"prepared": input_record, "script_bytes": len(script.encode()), "source_hash": source_hash}, indent=2))

    if args.submit:
        cfg_view = kaggle_cmd(args.account, "config", "view")
        assert re.search(r"username:\s*" + re.escape(owner), cfg_view), cfg_view
        ds_flag = run_dir / "dataset_uploaded.json"
        if not ds_flag.exists():
            ds_out = kaggle_cmd(args.account, "datasets", "create", "-p", str(run_dir / "upload"))
            ds_flag.write_text(json.dumps({"dataset": input_record["dataset"], "output": ds_out, "uploaded_at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
            print("Dataset uploaded:", ds_out.strip())
            import time
            time.sleep(10)

        out = kaggle_cmd(args.account, "kernels", "push", "-p", str(build_dir), "--accelerator", "NvidiaTeslaT4", "--timeout", "14400")
        ver = re.search(r"Kernel version (\d+) successfully pushed", out)
        url = re.search(r"https://www\.kaggle\.com/code/([^\s]+)", out)
        rec = {
            "state": "submitted" if ver else "submission_uncertain",
            "account": args.account,
            "owner": owner,
            "kernel": url[1].rstrip("/") if url else kernel_id,
            "version": int(ver[1]) if ver else None,
            "source_hash": source_hash,
            "dataset": input_record["dataset"],
            "timeout": 14400,
            "cli_output": out,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "submission.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
