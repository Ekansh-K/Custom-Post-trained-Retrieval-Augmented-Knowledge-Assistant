#!/usr/bin/env python3
"""Run the GPU VRAM fit probe and write artifacts/gpu_fit.json."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Standby must be set before Unsloth/vLLM import for GRPO.
os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "models.yaml"),
        help="Path to models.yaml",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "artifacts" / "gpu_fit.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--no-sft-4096",
        action="store_true",
        help="Skip optional SFT peak measurement at seq 4096",
    )
    args = parser.parse_args()

    from posttrain.gpu_probe import run_probe

    run_probe(
        config_path=args.config,
        out_path=args.out,
        also_sft_4096=not args.no_sft_4096,
    )


if __name__ == "__main__":
    main()
