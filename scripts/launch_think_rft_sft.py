"""Package and submit Stage 1 Scaled <think>-RFT SFT + locked 256-dev eval to Kaggle."""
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
    "src/posttrain/rl/training_preflight.py",
    "src/posttrain/rl/upgraded_eval_runner.py",
    "src/posttrain/rl/think_rft_sft_runner.py",
]

DEPENDENCIES = [
    "transformers==5.3.0",
    "accelerate==1.10.1",
    "bm25s==0.3.11",
    "huggingface-hub==1.5.0",
    "peft==0.18.1",
    "safetensors==0.7.0",
]

ACCOUNT_OWNERS = {1: "ekanshkhullar", 2: "khullarekansh", 3: "ekanshgit", 4: "akshitad23", 5: "ek0998"}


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
            [py, "-c", "import sys; sys.path.insert(0, 'src'); from posttrain.rl.think_rft_sft_runner import run_think_rft_sft_and_eval; print('CLEAN_IMPORT_OK')"],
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
    parser.add_argument("--account", type=int, default=2, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--rft-json", type=Path, required=True)
    parser.add_argument("--dev-json", type=Path, default=REPO_ROOT / "scratch/hotpot-repair/qwen35-paired-sft-v1/outputs/access-results/data.json")
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "scratch/hotpot-repair/qwen35-think-rft-sft-v1")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-max-seconds", type=float, default=9000.0)
    parser.add_argument("--search-repeat", type=int, default=1)
    parser.add_argument("--reuse-dataset", type=str, default=None)
    parser.add_argument("--slug-suffix", type=str, default="")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()

    owner = ACCOUNT_OWNERS[args.account]
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "submission.json").exists():
        raise FileExistsError(f"Submission already exists at {run_dir / 'submission.json'}")

    # Strip dev_data down to strictly dev + corpus + control_ids (keeps private dataset compact & clean)
    rft_traces = json.loads(args.rft_json.read_text())
    full_dev = json.loads(args.dev_json.read_text())
    compact_dev = {
        "dev": full_dev["dev"],
        "corpus": full_dev["corpus"],
        "control_ids": full_dev.get("control_ids", []),
    }
    bundle = {"rft_traces": rft_traces, "dev_data": compact_dev}
    payload = json.dumps(bundle, sort_keys=True).encode()
    digest = hashlib.sha256(payload).hexdigest()
    filename = f"think-rft-sft-{digest[:12]}.json"
    dataset_slug = args.reuse_dataset or f"{owner}/ta-hotpot-think-rft-sft-{digest[:12]}"

    upload_dir = run_dir / "upload"
    upload_dir.mkdir(exist_ok=True)
    (upload_dir / filename).write_bytes(payload)
    (upload_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": dataset_slug,
                "title": "Private Hotpot Think RFT SFT Bundle",
                "licenses": [{"name": "other"}],
                "description": "Verified unseen <think>+<search>+<answer> RFT traces and locked 256-dev benchmark.",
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
        "account": args.account,
        "owner": owner,
        "rft_trace_count": len(rft_traces),
        "dev_count": len(compact_dev["dev"]),
    }
    (run_dir / "input_record.json").write_text(json.dumps(input_record, indent=2) + "\n")

    sources = {rel: (REPO_ROOT / rel).read_text() for rel in REQUIRED_SRC_FILES}
    clean_import_check(sources)

    cfg = {
        "experiment": f"qwen35-think-rft-sft{args.slug_suffix}-v1",
        "model": {
            "name": "qwen35-9b",
            "model_id": "Qwen/Qwen3.5-9B",
            "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        },
        "dense_model_id": "BAAI/bge-small-en-v1.5",
        "reranker": {
            "model_id": "BAAI/bge-reranker-v2-m3",
            "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        },
        "dependencies": DEPENDENCIES,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_r * 2,
        "lr": args.lr,
        "grad_accum": 1,
        "initial_amp_scale": 32.0,
        "search_repeat": args.search_repeat,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "max_train_history": 2816,
        "max_train_actions": 384,
        "train_max_seconds": args.train_max_seconds,
        "run_controls": True,
        "passage_tokens": 256,
        "max_observation_tokens": 768,
        "max_context": 4096,
        "max_new_tokens": 256,
        "seed": args.seed,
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
root = Path('/kaggle/working/sft-code')
for name, text in SOURCES.items():
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
try:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependencies']])
    matches = list(Path('/kaggle/input').rglob(INPUT['filename']))
    if len(matches) != 1:
        raise ValueError(f"Expected 1 bundle JSON, found {len(matches)}")
    payload = matches[0].read_bytes()
    if hashlib.sha256(payload).hexdigest() != INPUT['sha256']:
        raise ValueError('Bundle checksum mismatch')
    bundle = json.loads(payload)
    output = Path('/kaggle/working/sft-results')
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / 'src'))
    from posttrain.rl.think_rft_sft_runner import run_think_rft_sft_and_eval
    run_think_rft_sft_and_eval(CONFIG, bundle['rft_traces'], bundle['dev_data'], str(output))
except Exception as error:
    Path('/kaggle/working/failure.json').write_text(
        json.dumps({'type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()}, indent=2)
    )
    raise
"""
    )
    compile(script, "hotpot_think_rft_sft.py", "exec")
    assert len(script.encode()) < 1_000_000

    build_dir = run_dir / "build"
    build_dir.mkdir(exist_ok=True)
    (build_dir / "hotpot_think_rft_sft.py").write_text(script)
    kernel_id = f"{owner}/ta-hotpot-qwen35-think-rft-sft{args.slug_suffix}"
    title_suffix = " " + args.slug_suffix.strip("-").upper() if args.slug_suffix else ""
    metadata = {
        "id": kernel_id,
        "title": f"TA Hotpot Qwen35 Think RFT SFT{title_suffix}",
        "code_file": "hotpot_think_rft_sft.py",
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
    (build_dir / "source_record.json").write_text(
        json.dumps({"source_hash": source_hash, "bytes": len(script.encode()), "config": cfg, "input": input_record}, indent=2) + "\n"
    )
    print(json.dumps({"prepared": input_record, "script_bytes": len(script.encode()), "source_hash": source_hash}, indent=2))

    if args.submit:
        cfg_view = kaggle_cmd(args.account, "config", "view")
        assert re.search(r"username:\s*" + re.escape(owner), cfg_view), cfg_view
        ds_flag = run_dir / "dataset_uploaded.json"
        if not args.reuse_dataset and not ds_flag.exists():
            ds_out = kaggle_cmd(args.account, "datasets", "create", "-p", str(upload_dir))
            ds_flag.write_text(json.dumps({"dataset": dataset_slug, "output": ds_out, "uploaded_at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
            print("Dataset uploaded:", ds_out.strip())
            import time
            time.sleep(10)
        out = kaggle_cmd(args.account, "kernels", "push", "-p", str(build_dir), "--accelerator", "NvidiaTeslaT4", "--timeout", "10800")
        ver = re.search(r"Kernel version (\d+) successfully pushed", out)
        url = re.search(r"https://www\.kaggle\.com/code/([^\s]+)", out)
        rec = {
            "state": "submitted" if ver else "submission_uncertain",
            "account": args.account,
            "owner": owner,
            "kernel": url[1].rstrip("/") if url else kernel_id,
            "version": int(ver[1]) if ver else None,
            "source_hash": source_hash,
            "dataset": dataset_slug,
            "timeout": 10800,
            "cli_output": out,
            "submitted_at": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "submission.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
