"""Package, verify imports in a clean directory, and submit upgraded HotpotQA evaluation jobs to Kaggle."""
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
    "src/posttrain/rl/gated_eval_runner.py",
]

DEPENDENCIES = [
    "transformers==5.3.0",
    "accelerate==1.10.1",
    "bm25s==0.3.11",
    "huggingface-hub==1.5.0",
    "peft==0.18.1",
    "safetensors==0.7.0",
]

PINNED_MODEL = {
    "name": "qwen35-9b",
    "model_id": "Qwen/Qwen3.5-9B",
    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}

PINNED_RERANKER = {
    "model_id": "BAAI/bge-reranker-v2-m3",
    "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
}

ADAPTER_SHA256 = "67dab8bb7174a516324159f53e2678c1490dc7a1fa8087aaf5e1be7a5af791d6"


def presets() -> dict[str, dict]:
    return {
        "env-upgrade": {
            "run_dir": REPO_ROOT / "scratch/hotpot-repair/qwen35-env-upgrade-v1",
            "account": 3,
            "owner": "ekanshgit",
            "kernel_id": "ekanshgit/ta-hotpot-qwen35-env-upgrade",
            "kernel_title": "TA Hotpot Qwen35 Env Upgrade",
            "input_record_path": REPO_ROOT / "scratch/hotpot-repair/qwen35-paired-sft-v1/input_record.json",
            "notebook_timeout": 10800,
            "config": {
                "experiment": "qwen35-env-upgrade-v1",
                "model": PINNED_MODEL,
                "use_adapter": True,
                "adapter_file_sha256": ADAPTER_SHA256,
                "dense_model_id": "BAAI/bge-small-en-v1.5",
                "dense_batch_size": 128,
                "reranker": PINNED_RERANKER,
                "reranker_batch_size": 8,
                "reranker_max_length": 512,
                "dependencies": DEPENDENCIES,
                "max_memory": {"0": "10GiB", "1": "12GiB"},
                "passage_tokens": 256,
                "max_observation_tokens": 768,
                "max_context": 4096,
                "max_new_tokens": 128,
                "max_searches": 2,
                "k": 3,
                "pool_k": 20,
                "bm25_pool_k": 60,
                "dense_pool_k": 60,
                "max_seconds": 9600,
                "arms": [
                    {
                        "name": "full256_bm25",
                        "retrieval": "bm25",
                        "prompt_mode": "production",
                        "graceful_stop": False,
                        "run_controls": False,
                        "max_new_tokens": 128,
                    },
                    {
                        "name": "full256_bm25_graceful",
                        "retrieval": "bm25",
                        "prompt_mode": "production",
                        "graceful_stop": True,
                        "run_controls": False,
                        "max_new_tokens": 128,
                    },
                    {
                        "name": "full256_hybrid_rerank_graceful",
                        "retrieval": "hybrid_rerank",
                        "prompt_mode": "production",
                        "graceful_stop": True,
                        "run_controls": True,
                        "max_new_tokens": 128,
                    },
                ],
            },
        },
        "think-search": {
            "run_dir": REPO_ROOT / "scratch/hotpot-repair/qwen35-think-search-v1",
            "account": 4,
            "owner": "akshitad23",
            "kernel_id": "akshitad23/ta-hotpot-qwen35-think-search",
            "kernel_title": "TA Hotpot Qwen35 Think Search",
            "input_record_path": REPO_ROOT / "scratch/hotpot-repair/qwen35-paired-sft-seed43-v1/input_record.json",
            "notebook_timeout": 12600,
            "config": {
                "experiment": "qwen35-think-search-v1",
                "model": PINNED_MODEL,
                "use_adapter": False,
                "dense_model_id": "BAAI/bge-small-en-v1.5",
                "dense_batch_size": 128,
                "reranker": PINNED_RERANKER,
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
                "max_seconds": 11400,
                "arms": [
                    {
                        "name": "base_concise_zero_think",
                        "retrieval": "hybrid_rerank",
                        "prompt_mode": "concise_zero_think",
                        "graceful_stop": True,
                        "run_controls": False,
                        "max_new_tokens": 128,
                    },
                    {
                        "name": "base_explicit_think_2shot",
                        "retrieval": "hybrid_rerank",
                        "prompt_mode": "explicit_think_2shot",
                        "graceful_stop": True,
                        "run_controls": True,
                        "max_new_tokens": 256,
                    },
                ],
            },
        },
        "k5-and-gated": {
            "run_dir": REPO_ROOT / "scratch/hotpot-repair/qwen35-k5-and-gated-v1",
            "account": 4,
            "owner": "akshitad23",
            "kernel_id": "akshitad23/ta-hotpot-qwen35-k5-and-gated",
            "kernel_title": "TA Hotpot Qwen35 K5 And Gated",
            "input_record_path": REPO_ROOT / "scratch/hotpot-repair/qwen35-paired-sft-seed43-v1/input_record.json",
            "notebook_timeout": 10800,
            "runner_fn": "gated",
            "config": {
                "experiment": "qwen35-k5-and-gated-v1",
                "model": PINNED_MODEL,
                "use_adapter": True,
                "adapter_file_sha256": ADAPTER_SHA256,
                "dense_model_id": "BAAI/bge-small-en-v1.5",
                "reranker": PINNED_RERANKER,
                "dependencies": DEPENDENCIES,
                "max_memory": {"0": "10GiB", "1": "12GiB"},
                "passage_tokens": 256,
                "max_context": 4096,
                "max_seconds": 9600,
            },
        },
        "gated-v2": {
            "run_dir": REPO_ROOT / "scratch/hotpot-repair/qwen35-gated-v2",
            "account": 4,
            "owner": "akshitad23",
            "kernel_id": "akshitad23/ta-hotpot-qwen35-gated-v2",
            "kernel_title": "TA Hotpot Qwen35 Gated V2",
            "input_record_path": REPO_ROOT / "scratch/hotpot-repair/qwen35-paired-sft-seed43-v1/input_record.json",
            "notebook_timeout": 10800,
            "config": {
                "experiment": "qwen35-gated-v2",
                "model": PINNED_MODEL,
                "use_adapter": True,
                "adapter_file_sha256": ADAPTER_SHA256,
                "dense_model_id": "BAAI/bge-small-en-v1.5",
                "reranker": PINNED_RERANKER,
                "dependencies": DEPENDENCIES,
                "max_memory": {"0": "10GiB", "1": "12GiB"},
                "passage_tokens": 256,
                "max_context": 4096,
                "max_seconds": 9600,
                "run_k5": False,
            },
        },
    }


def fp(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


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
            [py, "-c", "import sys; sys.path.insert(0, 'src'); from posttrain.rl.upgraded_eval_runner import run_experiment; print('CLEAN_IMPORT_OK')"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0 or "CLEAN_IMPORT_OK" not in res.stdout:
            raise RuntimeError(f"Clean import check failed:\n{res.stdout}\n{res.stderr}")


def build_package(spec: dict) -> dict:
    run_dir: Path = spec["run_dir"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "submission.json").exists():
        raise FileExistsError(f"Submission already exists at {run_dir / 'submission.json'}")

    inputs = json.loads(spec["input_record_path"].read_text())
    assert inputs["account"] == spec["account"] and inputs["owner"] == spec["owner"]

    sources = {rel: (REPO_ROOT / rel).read_text() for rel in REQUIRED_SRC_FILES}
    clean_import_check(sources)

    cfg = dict(spec["config"])
    source_hash = fp({"sources": sources, "config": cfg, "input": inputs})
    cfg["source_hash"] = source_hash

    script = (
        "import os, sys, subprocess, json, hashlib, traceback, shutil\n"
        "from pathlib import Path\n"
        "os.environ.update(USE_TF='0', USE_FLAX='0', JAX_PLATFORMS='cpu', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true')\n"
        f"CONFIG = {cfg!r}\n"
        f"SOURCES = {sources!r}\n"
        f"INPUT = {inputs!r}\n"
        """
root = Path('/kaggle/working/upgrade-code')
for name, text in SOURCES.items():
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
try:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependencies']])
    matches = list(Path('/kaggle/input').rglob(INPUT['filename']))
    if len(matches) != 1:
        raise ValueError(f"Expected 1 canonical JSON input, found {len(matches)}: {matches}")
    payload = matches[0].read_bytes()
    if hashlib.sha256(payload).hexdigest() != INPUT['sha256']:
        raise ValueError('Canonical JSON checksum mismatch')
    output = Path('/kaggle/working/upgrade-results')
    output.mkdir(parents=True, exist_ok=True)
    if CONFIG.get('use_adapter'):
        for filename, record in INPUT['files'].items():
            fmatches = list(Path('/kaggle/input').rglob(filename))
            if len(fmatches) != 1:
                raise ValueError(f"Missing or ambiguous adapter input: {filename}")
            src = fmatches[0]
            if src.stat().st_size != record['bytes'] or hashlib.sha256(src.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f"Adapter input checksum differs: {filename}")
            target = output / record['output']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
    sys.path.insert(0, str(root / 'src'))
    if CONFIG.get('experiment', '').startswith(('qwen35-k5-and-gated', 'qwen35-gated-v2')):
        from posttrain.rl.gated_eval_runner import run_gated_experiment
        run_gated_experiment(CONFIG, json.loads(payload), str(output))
    else:
        from posttrain.rl.upgraded_eval_runner import run_experiment
        run_experiment(CONFIG, json.loads(payload), str(output))
except Exception as error:
    Path('/kaggle/working/failure.json').write_text(
        json.dumps({'type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()}, indent=2)
    )
    raise
"""
    )
    compile(script, "hotpot_upgrade.py", "exec")
    assert len(script.encode()) < 1_000_000, f"Script too large: {len(script.encode())} bytes"

    build_dir = run_dir / "build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "hotpot_upgrade.py").write_text(script)
    metadata = {
        "id": spec["kernel_id"],
        "title": spec["kernel_title"],
        "code_file": "hotpot_upgrade.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [inputs["dataset"]],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (build_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source_record = {
        "source_hash": source_hash,
        "source_files": len(sources),
        "bytes": len(script.encode()),
        "config": cfg,
        "input": inputs,
    }
    (build_dir / "source_record.json").write_text(json.dumps(source_record, indent=2) + "\n")
    return source_record


def kaggle_cmd(account: int, *args: str) -> str:
    res = subprocess.run(
        [sys.executable, SELECTOR, "--account", str(account), *args],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Kaggle CLI failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    return res.stdout


def submit_package(spec: dict, source_record: dict) -> dict:
    run_dir: Path = spec["run_dir"]
    sub_path = run_dir / "submission.json"
    if sub_path.exists():
        raise FileExistsError(f"Submission already recorded: {sub_path}")

    cfg_view = kaggle_cmd(spec["account"], "config", "view")
    assert re.search(r"username:\s*" + re.escape(spec["owner"]), cfg_view), cfg_view
    quota_raw = kaggle_cmd(spec["account"], "quota", "--format", "json")
    values = json.JSONDecoder().raw_decode(quota_raw[quota_raw.index("[") :])[0]
    remaining = float(next(r["remaining"] for r in values if r["resource"] == "GPU").removesuffix("h"))
    assert remaining >= 2 * spec["notebook_timeout"] / 3600, f"Low quota: {remaining}h"

    record = {
        "state": "submission_started",
        "account": spec["account"],
        "owner": spec["owner"],
        "kernel": spec["kernel_id"],
        "source_hash": source_record["source_hash"],
        "timeout": spec["notebook_timeout"],
        "quota_before": values,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    sub_path.write_text(json.dumps(record, indent=2) + "\n")

    out = kaggle_cmd(
        spec["account"],
        "kernels",
        "push",
        "-p",
        str(run_dir / "build"),
        "--accelerator",
        "NvidiaTeslaT4",
        "--timeout",
        str(spec["notebook_timeout"]),
    )
    ver = re.search(r"Kernel version (\d+) successfully pushed", out)
    url = re.search(r"https://www\.kaggle\.com/code/([^\s]+)", out)
    record.update(
        state="submitted" if ver else "submission_uncertain",
        version=int(ver[1]) if ver else None,
        kernel=url[1].rstrip("/") if url else spec["kernel_id"],
        cli_output=out,
        submitted_at=datetime.now(timezone.utc).isoformat(),
    )
    sub_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", choices=sorted(presets().keys()))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()

    spec = presets()[args.preset]
    rec = build_package(spec)
    print(json.dumps({"built": args.preset, "bytes": rec["bytes"], "source_hash": rec["source_hash"]}, indent=2))
    if args.submit:
        sub = submit_package(spec, rec)
        print(json.dumps({"submitted": args.preset, "kernel": sub["kernel"], "version": sub["version"], "state": sub["state"]}, indent=2))


if __name__ == "__main__":
    main()
