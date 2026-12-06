#!/usr/bin/env python3
"""Run the repaired, token-preserving reader/search policy experiment."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from posttrain.config import load_config
from posttrain.rl.repair import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/hotpot_repair.json')
    parser.add_argument('--output', default='scratch/hotpot-repair/local-run')
    parser.add_argument('--mode', choices=['reader', 'search'])
    parser.add_argument('--profile', default='smoke')
    parser.add_argument('--adapter', help='Exact starting adapter, if available')
    parser.add_argument('--prepared-data', help='Frozen training/dev/corpus JSON')
    parser.add_argument('--cache-dir', default='/data/TA_Project/cache/huggingface',
                        help='Local Hugging Face cache on the data volume')
    args = parser.parse_args()
    os.environ.setdefault('HF_HOME', args.cache_dir)
    os.environ.setdefault('USE_TF', '0')
    os.environ.setdefault('USE_FLAX', '0')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    cfg = load_config(args.config)
    if 'model_revision' not in cfg:
        parser.error('Historical configs/search_grpo.yaml is not a repaired run manifest; use configs/hotpot_repair.json')
    if args.profile != 'smoke':
        if args.profile not in cfg['profiles']:
            parser.error('Unknown experiment profile')
        cfg = {**cfg, **cfg['profiles'][args.profile], 'profile': args.profile}
    if args.mode:
        cfg['modes'] = [args.mode]
    if args.adapter:
        if not (Path(args.adapter) / 'adapter_model.safetensors').is_file():
            parser.error('Requested starting adapter weights are missing')
        cfg['adapter'] = args.adapter
    excluded = []
    for file in ['data/eval/eval_ids.json', 'data/eval/test_ids.json']:
        excluded.extend(json.loads(Path(file).read_text()))
    prepared = json.loads(Path(args.prepared_data).read_text()) if args.prepared_data else None
    run(cfg, args.output, excluded, prepared_data=prepared)


if __name__ == '__main__':
    main()
