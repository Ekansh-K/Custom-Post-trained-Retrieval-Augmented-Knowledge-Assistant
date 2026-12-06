"""Launch the one-shot 500-question held-out HotpotQA final test evaluation across Kaggle Accounts 2-5.

Arms (all evaluated on the exact same frozen 500-question final test split and 20,855-doc corpus):
- base-raw (Acc 2): Raw untouched Qwen/Qwen3.5-9B (no SFT/RL/adapter), 96-tok BM25 k=3, hard stop.
- v0-sft128 (Acc 3): Prior baseline ordinary-SFT128, 96-tok BM25 k=3, hard stop.
- stage2-rl (Acc 4): Frozen Stage 2 unified <think> Dr. GRPO winner (step_060), 256-tok Hybrid+Rerank k=3, graceful stop + 64-q distractor control.
- g2-and-b1 (Acc 5): Dual-phase adapter-gated G2 (simultaneously saves untouched base 9B <think> B1 from Phase A at zero extra cost), 256-tok Hybrid+Rerank k=3, graceful stop.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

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

ACCOUNT_OWNERS = {1: "ekanshkhullar", 2: "khullarekansh", 3: "ekanshgit", 4: "akshitad23", 5: "ek0998"}

SFT128_ADAPTER = REPO_ROOT / "scratch/hotpot-repair/qwen35-sft-comparison-v2/outputs/access-results/ordinary/adapter"
STAGE2_ADAPTER = REPO_ROOT / "scratch/hotpot-repair/qwen35-stage2-drgrpo-v1/outputs/stage2_drgrpo_step_060"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fp(v) -> str:
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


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
            [py, "-c", "import sys; sys.path.insert(0, 'src'); from posttrain.rl.upgraded_eval_runner import run_experiment; from posttrain.rl.gated_eval_runner import run_gated_experiment; print('CLEAN_IMPORT_OK')"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0 or "CLEAN_IMPORT_OK" not in res.stdout:
            raise RuntimeError(f"Clean import check failed:\n{res.stdout}\n{res.stderr}")


def kaggle_run(account: int, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, SELECTOR, "--account", str(account), *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


def arm_specs(data_path: Path) -> dict[str, dict]:
    sft128_sha = sha256_file(SFT128_ADAPTER / "adapter_model.safetensors")
    stage2_sha = sha256_file(STAGE2_ADAPTER / "adapter_model.safetensors")
    return {
        "base-raw": {
            "account": 2,
            "slug": "ta-hotpot-final500-baseraw",
            "title": "TA Hotpot Final500 Baseraw",
            "runner": "upgraded",
            "adapter_dir": None,
            "config": {
                "experiment": "final500-base-raw-96-bm25",
                "model": PINNED_MODEL,
                "use_adapter": False,
                "dependencies": DEPENDENCIES,
                "max_memory": {"0": "10GiB", "1": "12GiB"},
                "passage_tokens": 96,
                "max_observation_tokens": 256,
                "max_context": 3072,
                "max_new_tokens": 128,
                "max_searches": 2,
                "k": 3,
                "pool_k": 20,
                "max_seconds": 16200,
                "arms": [
                    {
                        "name": "base_raw_96_bm25",
                        "retrieval": "bm25",
                        "prompt_mode": "production",
                        "graceful_stop": False,
                        "run_controls": False,
                        "max_new_tokens": 128,
                    }
                ],
            },
        },
        "v0-sft128": {
            "account": 3,
            "slug": "ta-hotpot-final500-v0-sft128",
            "title": "TA Hotpot Final500 V0 SFT128",
            "runner": "upgraded",
            "adapter_dir": SFT128_ADAPTER,
            "config": {
                "experiment": "final500-v0-sft128-96-bm25",
                "model": PINNED_MODEL,
                "use_adapter": True,
                "adapter_file_sha256": sft128_sha,
                "dependencies": DEPENDENCIES,
                "max_memory": {"0": "10GiB", "1": "12GiB"},
                "passage_tokens": 96,
                "max_observation_tokens": 256,
                "max_context": 3072,
                "max_new_tokens": 128,
                "max_searches": 2,
                "k": 3,
                "pool_k": 20,
                "max_seconds": 16200,
                "arms": [
                    {
                        "name": "v0_sft128_96_bm25",
                        "retrieval": "bm25",
                        "prompt_mode": "production",
                        "graceful_stop": False,
                        "run_controls": False,
                        "max_new_tokens": 128,
                    }
                ],
            },
        },
        "stage2-rl": {
            "account": 4,
            "slug": "ta-hotpot-final500-stage2-rl",
            "title": "TA Hotpot Final500 Stage2 RL",
            "runner": "upgraded",
            "adapter_dir": STAGE2_ADAPTER,
            "config": {
                "experiment": "final500-stage2-drgrpo-step060",
                "model": PINNED_MODEL,
                "use_adapter": True,
                "adapter_file_sha256": stage2_sha,
                "dense_model_id": "BAAI/bge-small-en-v1.5",
                "dense_batch_size": 128,
                "reranker": PINNED_RERANKER,
                "reranker_batch_size": 16,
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
                "max_seconds": 16200,
                "arms": [
                    {
                        "name": "stage2_drgrpo_step_060",
                        "retrieval": "hybrid_rerank",
                        "prompt_mode": "explicit_think_2shot",
                        "graceful_stop": True,
                        "run_controls": True,
                        "max_new_tokens": 256,
                    }
                ],
            },
        },
        "g2-and-b1": {
            "account": 5,
            "slug": "ta-hotpot-final500-g2-and-b1",
            "title": "TA Hotpot Final500 G2 And B1",
            "runner": "gated",
            "adapter_dir": SFT128_ADAPTER,
            "config": {
                "experiment": "final500-g2-gated-and-b1-think",
                "model": PINNED_MODEL,
                "use_adapter": True,
                "adapter_file_sha256": sft128_sha,
                "dense_model_id": "BAAI/bge-small-en-v1.5",
                "dense_batch_size": 128,
                "reranker": PINNED_RERANKER,
                "reranker_batch_size": 16,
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
                "run_k5": False,
                "max_seconds": 16200,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["base-raw", "v0-sft128", "stage2-rl", "g2-and-b1"], required=True)
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--kick-retries", type=int, default=4)
    args = parser.parse_args()

    spec = arm_specs(args.data_json)[args.arm]
    acc = spec["account"]
    owner = ACCOUNT_OWNERS[acc]
    run_dir = REPO_ROOT / f"scratch/hotpot-repair/final-500-test/{args.arm}"
    run_dir.mkdir(parents=True, exist_ok=True)

    data_sha = sha256_file(args.data_json)
    dataset_slug = f"{owner}/ta-hotpot-final500-{args.arm}-{data_sha[:8]}"
    upload_dir = run_dir / "upload"
    if upload_dir.exists():
        shutil.rmtree(upload_dir)
    upload_dir.mkdir()
    shutil.copy2(args.data_json, upload_dir / args.data_json.name)

    adapter_files: dict[str, str] = {}
    if spec["adapter_dir"] is not None:
        ad_dir: Path = spec["adapter_dir"]
        for fname in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(ad_dir / fname, upload_dir / fname)
            adapter_files[fname] = sha256_file(ad_dir / fname)

    (upload_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": dataset_slug,
                "title": f"Private Hotpot Final500 {args.arm}",
                "licenses": [{"name": "other"}],
                "description": f"Frozen one-shot 500-question final HotpotQA test bundle for {args.arm}.",
            },
            indent=2,
        )
        + "\n"
    )

    sources = {rel: (REPO_ROOT / rel).read_text() for rel in REQUIRED_SRC_FILES}
    clean_import_check(sources)

    input_record = {
        "dataset": dataset_slug,
        "data_filename": args.data_json.name,
        "data_sha256": data_sha,
        "adapter_files": adapter_files,
        "account": acc,
        "owner": owner,
    }
    cfg = dict(spec["config"])
    source_hash = fp({"sources": sources, "config": cfg, "input": input_record})
    cfg["source_hash"] = source_hash

    runner_call = (
        "from posttrain.rl.gated_eval_runner import run_gated_experiment\n"
        "    run_gated_experiment(CONFIG, data, str(output))"
        if spec["runner"] == "gated"
        else "from posttrain.rl.upgraded_eval_runner import run_experiment\n"
        "    run_experiment(CONFIG, data, str(output))"
    )

    script = (
        "import os, sys, subprocess, json, hashlib, shutil, traceback\n"
        "from pathlib import Path\n"
        "os.environ.update(USE_TF='0', USE_FLAX='0', JAX_PLATFORMS='cpu', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true')\n"
        f"CONFIG = {cfg!r}\n"
        f"SOURCES = {sources!r}\n"
        f"INPUT = {input_record!r}\n"
        f"""
root = Path('/kaggle/working/eval-code')
for name, text in SOURCES.items():
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
try:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependencies']])
    matches = list(Path('/kaggle/input').rglob(INPUT['data_filename']))
    if len(matches) != 1:
        raise ValueError(f"Expected 1 data JSON, found {{len(matches)}}")
    raw = matches[0].read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT['data_sha256']:
        raise ValueError('Final 500-test data checksum mismatch')
    data = json.loads(raw)
    output = Path('/kaggle/working/eval-results')
    output.mkdir(parents=True, exist_ok=True)
    if INPUT['adapter_files']:
        ad_dst = output / 'input-adapter'
        ad_dst.mkdir(parents=True, exist_ok=True)
        for fname, expected_sha in INPUT['adapter_files'].items():
            am = list(Path('/kaggle/input').rglob(fname))
            if len(am) != 1:
                raise ValueError(f"Expected 1 {{fname}}, found {{len(am)}}")
            b = am[0].read_bytes()
            if hashlib.sha256(b).hexdigest() != expected_sha:
                raise ValueError(f"Adapter checksum mismatch for {{fname}}")
            (ad_dst / fname).write_bytes(b)
    sys.path.insert(0, str(root / 'src'))
    {runner_call}
except Exception as error:
    Path('/kaggle/working/failure.json').write_text(
        json.dumps({{'type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()}}, indent=2)
    )
    raise
"""
    )
    compile(script, "hotpot_final500.py", "exec")
    assert len(script.encode()) < 1_000_000

    build_dir = run_dir / "build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "hotpot_final500.py").write_text(script)
    kernel_id = f"{owner}/{spec['slug']}"
    metadata = {
        "id": kernel_id,
        "title": spec["title"],
        "code_file": "hotpot_final500.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [dataset_slug],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (build_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (run_dir / "input_record.json").write_text(json.dumps(input_record, indent=2) + "\n")
    print(json.dumps({"arm": args.arm, "kernel": kernel_id, "dataset": dataset_slug, "source_hash": source_hash[:16]}, indent=2), flush=True)

    if not args.submit:
        return

    # 1. Create dataset and wait until status == ready before pushing kernel!
    ds_flag = run_dir / "dataset_uploaded.json"
    if not ds_flag.exists():
        ds_res = kaggle_run(acc, "datasets", "create", "-p", str(upload_dir))
        if ds_res.returncode != 0 and "already exists" not in (ds_res.stdout + ds_res.stderr).lower():
            raise RuntimeError(f"Dataset upload failed: {ds_res.stdout}\n{ds_res.stderr}")
        ds_flag.write_text(json.dumps({"dataset": dataset_slug, "uploaded_at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    for _ in range(24):
        st = kaggle_run(acc, "datasets", "status", dataset_slug).stdout.strip().lower()
        if "ready" in st:
            break
        time.sleep(5)
    print(f"[{args.arm}] dataset ready: {dataset_slug}", flush=True)

    # 2. Push with automatic delete-and-repush loop until RUNNING!
    for attempt in range(1, args.kick_retries + 1):
        if attempt > 1:
            kaggle_run(acc, "kernels", "delete", "-y", kernel_id)
            time.sleep(6)
        push = kaggle_run(acc, "kernels", "push", "-p", str(build_dir), "--accelerator", "NvidiaTeslaT4", "--timeout", "18000")
        print(f"[{args.arm}] attempt {attempt} push rc={push.returncode}: {(push.stdout + push.stderr).strip().splitlines()[-1:]}", flush=True)
        if push.returncode != 0:
            raise RuntimeError(f"Push failed on attempt {attempt}: {push.stdout}\n{push.stderr}")
        for _ in range(4):
            time.sleep(8)
            st = kaggle_run(acc, "kernels", "status", kernel_id).stdout.strip()
            if "RUNNING" in st:
                rec = {
                    "arm": args.arm,
                    "account": acc,
                    "kernel": kernel_id,
                    "dataset": dataset_slug,
                    "source_hash": source_hash,
                    "attempt": attempt,
                    "status": "RUNNING",
                    "submitted_at": datetime.now(timezone.utc).isoformat(),
                }
                (run_dir / "submission.json").write_text(json.dumps(rec, indent=2) + "\n")
                print(f"[{args.arm}] {kernel_id}: NOW RUNNING on attempt {attempt}!", flush=True)
                return
        print(f"[{args.arm}] attempt {attempt} still queued; retrying...", flush=True)
    raise RuntimeError(f"[{args.arm}] {kernel_id} stayed queued after {args.kick_retries} attempts")


if __name__ == "__main__":
    main()
