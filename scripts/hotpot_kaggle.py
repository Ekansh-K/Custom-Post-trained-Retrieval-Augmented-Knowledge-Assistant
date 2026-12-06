#!/usr/bin/env python3
"""Build and run private Hotpot mechanics pilots through the Kaggle selector."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
SELECTOR = Path('/home/muthibazz/.agents/skills/kaggle-accounts/scripts/kaggle_account.py')
RUNTIME_ENV = {'CUDA_VISIBLE_DEVICES': '0', 'TOKENIZERS_PARALLELISM': 'false',
    'HF_HUB_DISABLE_XET': '1', 'WANDB_DISABLED': 'true', 'USE_TF': '0', 'USE_FLAX': '0',
    'JAX_PLATFORMS': 'cpu', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false'}
FILES = [
    'scripts/prepare_hotpot_diagnosis.py',
    'src/posttrain/__init__.py', 'src/posttrain/data/__init__.py',
    'src/posttrain/data/hotpot.py', 'src/posttrain/eval/__init__.py',
    'src/posttrain/eval/metrics.py', 'src/posttrain/generate/__init__.py',
    'src/posttrain/generate/run.py', 'src/posttrain/rl/__init__.py',
    'src/posttrain/rl/reward.py',
    'src/posttrain/rl/search_format.py', 'src/posttrain/rl/search_reward.py',
    'src/posttrain/rl/trajectory.py', 'src/posttrain/rl/repair.py', 'src/posttrain/rl/diagnose.py',
    'src/posttrain/rl/grounded.py',
    'src/posttrain/rl/corrections.py',
    'src/posttrain/rl/evidence.py',
    'src/posttrain/retrieve/__init__.py', 'src/posttrain/retrieve/bm25.py',
]


def json_response(text):
    decoder = json.JSONDecoder()
    for match in re.finditer(r'[\[{]', text):
        try:
            return decoder.raw_decode(text[match.start():])[0]
        except json.JSONDecodeError:
            continue
    raise ValueError('No JSON value in Kaggle response')


def command(account, args):
    result = subprocess.run([sys.executable, str(SELECTOR), '--account', str(account), *args],
                            capture_output=True, text=True)
    print(result.stderr, end='', file=sys.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def build(owner, output, config, *, prepared_data=None, dataset_source=None):
    config = {**config, 'runtime_env': RUNTIME_ENV}
    sources = {name: (ROOT / name).read_text() for name in FILES}
    excluded = []
    for name in ['eval_ids.json', 'test_ids.json']:
        excluded.extend(json.loads((ROOT / 'data/eval' / name).read_text()))
    if prepared_data:
        excluded = sorted(set(excluded) | set(prepared_data.get('excluded_ids', [])) |
                          set(prepared_data.get('reserved_audit_ids', [])))
    digest = hashlib.sha256(json.dumps({'sources': sources, 'config': config,
        'excluded_ids': sorted(excluded), 'prepared_data': prepared_data,
        'dataset_source': dataset_source}, sort_keys=True).encode()).hexdigest()
    config = {**config, 'source_hash': digest}
    runner = {'repair': 'posttrain.rl.repair', 'tool-diagnosis': 'posttrain.rl.diagnose',
              'grounded-ablation': 'posttrain.rl.grounded',
              'evidence-selection': 'posttrain.rl.evidence'}[config.get('experiment', 'repair')]
    data_input = None
    if dataset_source:
        if not prepared_data:
            raise ValueError('A dataset input requires frozen prepared data')
        checksum = hashlib.sha256(json.dumps(prepared_data, sort_keys=True).encode()).hexdigest()
        data_input = {'dataset': dataset_source, 'filename': 'hotpot-data-' + checksum[:12] + '.json',
                      'sha256': checksum}
        load_data = (
            f"matches = list(Path('/kaggle/input').rglob({data_input['filename']!r}))\n"
            "if len(matches) != 1: raise ValueError('Expected one frozen Hotpot dataset input')\n"
            "input_bytes = matches[0].read_bytes()\n"
            f"if hashlib.sha256(input_bytes).hexdigest() != {checksum!r}: raise ValueError('Hotpot input checksum mismatch')\n"
            "PREPARED_DATA = json.loads(input_bytes)\n")
    else:
        payload = base64.b64encode(zlib.compress(json.dumps(prepared_data).encode())).decode()
        load_data = f'PREPARED_DATA = json.loads(zlib.decompress(base64.b64decode({payload!r})))\n'
    source = (
        'import os, sys, subprocess, json, base64, zlib, hashlib\nfrom pathlib import Path\n'
        f'os.environ.update({RUNTIME_ENV!r})\n'
        f'CONFIG = {config!r}\n'
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *CONFIG['dependencies']])\n"
        f'SOURCES = {sources!r}\n'
        "root = Path('/kaggle/working/hotpot-code')\n"
        'for name, content in SOURCES.items():\n'
        '    target = root / name\n    target.parent.mkdir(parents=True, exist_ok=True)\n'
        '    target.write_text(content)\n'
        "sys.path.insert(0, str(root / 'src'))\n"
        f'EXCLUDED_IDS = {excluded!r}\n'
        + load_data +
        'try:\n'
        f'    from {runner} import run\n'
        "    run(CONFIG, '/kaggle/working/hotpot-results', EXCLUDED_IDS, prepared_data=PREPARED_DATA)\n"
        'except Exception as error:\n'
        '    import traceback\n'
        "    Path('/kaggle/working/failure.json').write_text(json.dumps({'type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()}, indent=2))\n"
        '    raise\n'
    )
    compile(source, 'hotpot.py', 'exec')
    if len(source.encode()) > 1_000_000:
        raise ValueError('Embedded notebook exceeds the upload budget; use --dataset-source for frozen data')
    slug = 'ta-hotpot-repair-' + config.get('profile', 'smoke')
    metadata = {'id': f'{owner}/{slug}', 'title': 'TA Hotpot Repair ' + config.get('profile', 'smoke'),
        'code_file': 'hotpot.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': True, 'enable_internet': True,
        'dataset_sources': [dataset_source] if dataset_source else [],
        'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'hotpot.py').write_text(source)
    (output / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (output / 'source_record.json').write_text(json.dumps({'source_hash': digest, 'config': config,
        'data_input': data_input, 'source_bytes': len(source.encode())}, indent=2) + '\n')
    return metadata, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'build', 'submit', 'status', 'logs', 'collect'])
    parser.add_argument('--account', type=int, required=True)
    parser.add_argument('--config', default='configs/hotpot_repair.json')
    parser.add_argument('--directory', default='scratch/hotpot-repair/smoke-v1')
    parser.add_argument('--timeout', type=int, default=3600)
    parser.add_argument('--prepared-data')
    parser.add_argument('--dataset-source', help='Private Kaggle input containing the checksum-verified frozen data')
    parser.add_argument('--exclude-data', action='append', default=[], help='Exclude all train/dev IDs from a prior frozen dataset')
    parser.add_argument('--profile', default='smoke')
    args = parser.parse_args()
    if args.exclude_data and args.action != 'prepare':
        parser.error('--exclude-data applies only when preparing a new frozen dataset')
    directory = Path(args.directory)
    record_file = directory / 'submission.json'
    if args.action in {'prepare', 'build', 'submit'}:
        if record_file.exists():
            raise SystemExit('Submission exists; reconcile status and outputs before retrying')
        config = json.loads((ROOT / args.config).read_text())
        if args.profile != 'smoke':
            if args.profile not in config['profiles']:
                parser.error('Unknown experiment profile')
            config = {**config, **config['profiles'][args.profile], 'profile': args.profile}
        if args.action == 'prepare':
            import os
            os.environ.setdefault('HF_HOME', '/data/TA_Project/cache/huggingface')
            from posttrain.rl.repair import prepare_data
            excluded = []
            for name in ['eval_ids.json', 'test_ids.json']:
                excluded.extend(json.loads((ROOT / 'data/eval' / name).read_text()))
            for name in args.exclude_data:
                previous = json.loads(Path(name).read_text())
                excluded.extend(r['id'] for r in previous['train'] + previous['dev'])
                excluded.extend(previous.get('reserved_audit_ids', []))
            data = prepare_data(config, excluded)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / 'data.json'
            if target.exists():
                raise SystemExit('Frozen data already exists; use a fresh experiment directory')
            target.write_text(json.dumps(data, indent=2) + '\n')
            print(json.dumps({'path': str(target), 'data_hash': data['data_hash'],
                'train': len(data['train']), 'dev': len(data['dev']),
                'reserved_audit': len(data.get('reserved_audit_ids', [])), 'corpus': len(data['corpus'])}))
            return
        identity = command(args.account, ['config', 'view'])
        match = re.search(r'(?im)^\s*-\s*username:\s*(\S+)', identity)
        if not match:
            raise SystemExit('Could not verify selected account identity')
        owner = match[1]
        prepared = json.loads(Path(args.prepared_data).read_text()) if args.prepared_data else None
        metadata, digest = build(owner, directory / 'build', config, prepared_data=prepared,
                                 dataset_source=args.dataset_source)
        print(json.dumps(metadata, indent=2))
        if args.action == 'build':
            return
        quota = json_response(command(args.account, ['quota', '--format', 'json']))
        remaining = float(next(x for x in quota if x['resource'] == 'GPU')['remaining'].removesuffix('h'))
        if not 600 <= args.timeout <= 3600 or remaining < 2 * args.timeout / 3600 + 1:
            raise SystemExit('Require at most one hour and quota for two allocated T4s plus a one-hour reserve')
        record = {'account': args.account, 'owner': owner, 'kernel': metadata['id'],
            'source_hash': digest, 'metadata': metadata, 'timeout': args.timeout,
            'quota': quota, 'state': 'submission_started',
            'submission_started_at': datetime.now(timezone.utc).isoformat()}
        record_file.write_text(json.dumps(record, indent=2) + '\n')
        try:
            response = command(args.account, ['kernels', 'push', '-p', str(directory / 'build'),
                '--accelerator', 'NvidiaTeslaT4', '--timeout', str(args.timeout)])
        except RuntimeError as error:
            record.update(state='submission_uncertain', error=str(error))
            record_file.write_text(json.dumps(record, indent=2) + '\n')
            raise
        print(response)
        version = re.search(r'Kernel version (\d+) successfully pushed', response)
        actual = re.search(r'https://www\.kaggle\.com/code/([^/\s]+/[^/\s]+)', response)
        record.update(state='submitted', version=int(version[1]) if version else None,
            cli_output=response, kernel=actual[1].rstrip('.') if actual else record['kernel'],
            submitted_at=datetime.now(timezone.utc).isoformat())
        record_file.write_text(json.dumps(record, indent=2) + '\n')
        if version is None or 'not valid' in response:
            raise SystemExit('Submission needs reconciliation; do not resubmit blindly')
    else:
        record = json.loads(record_file.read_text())
        if args.account != record['account']:
            raise SystemExit('Use the account that owns the submitted run')
        if args.action == 'collect':
            if not record.get('version'):
                raise SystemExit('Submitted version is unknown')
            print(command(args.account, ['kernels', 'output', record['kernel'] + '/' + str(record['version']),
                '-p', str(directory / 'outputs')]))
        else:
            print(command(args.account, ['kernels', args.action, record['kernel']]))


if __name__ == '__main__':
    main()
