#!/usr/bin/env python3
"""Build a checksummed source/data package and a Kaggle inference notebook."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_SHA256 = "67dab8bb7174a516324159f53e2678c1490dc7a1fa8087aaf5e1be7a5af791d6"


def cell(kind, text):
    text = textwrap.dedent(text).strip() + "\n"
    if kind == "code":
        compile(text, "kaggle-notebook-cell", "exec")
        return {"id": hashlib.sha256(text.encode()).hexdigest()[:12], "cell_type": kind, "metadata": {}, "source": text.splitlines(True), "execution_count": None, "outputs": []}
    return {"id": hashlib.sha256(text.encode()).hexdigest()[:12], "cell_type": kind, "metadata": {}, "source": text.splitlines(True)}


def build(output, *, root=ROOT):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in (root / "src/posttrain").rglob("*")
                   if p.is_file() and p.suffix in {".py", ".html", ".css", ".js"})
    files += [root / name for name in (
        "configs/qdrant.hotpot.yaml", "configs/generation.hotpot.yaml",
        "requirements-qdrant.txt", "requirements-api.txt", "requirements-generation.txt",
        "scripts/serve_retrieval_api.py", "scripts/import_local_qdrant.py",
        "data/indexes/hotpot_qdrant_v1/artifact.json", "data/indexes/hotpot_qdrant_v1/documents.json",
        "data/indexes/hotpot_qdrant_v1/vectors.npy", "data/processed/hotpot_qdrant_v1/manifest.json",
        "data/processed/hotpot_qdrant_v1/corpus.json", "data/processed/hotpot_qdrant_v1/dev.json")]
    manifest = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    archive = output / "hotpot-runtime.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as packed:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(root).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            packed.writestr(info, path.read_bytes())
        info = zipfile.ZipInfo("runtime-manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        packed.writestr(info, json.dumps(manifest, sort_keys=True, indent=2))
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True, indent=2).encode()).hexdigest()
    cells = [cell("markdown", """
        # Original Qwen generation with Qdrant

        Run on GPU T4 x2. Attach the output of `akshitad23/ta-hotpot-qwen35-gated-v2`
        and the private dataset containing `hotpot-runtime.zip`.

        This notebook verifies the original adapter, restores the frozen reconstructed retrieval snapshot,
        and checks the API with three development questions. It performs no training or reserved final test.
        Results do not reproduce the historical experiment. The API binds to loopback inside Kaggle.
        This notebook does not publish a public endpoint or connect the laptop browser to the GPU session.
    """), cell("code", f'''
        import hashlib, json, os, subprocess, sys, time, zipfile
        from pathlib import Path

        EXPECTED_ADAPTER_SHA256 = {ADAPTER_SHA256!r}
        EXPECTED_PACKAGE_SHA256 = {archive_sha!r}
        EXPECTED_MANIFEST_SHA256 = {manifest_sha!r}
        hardware = json.loads(subprocess.check_output([sys.executable, '-c',
            'import json, torch; print(json.dumps([{{"name": torch.cuda.get_device_name(i), "free_gib": torch.cuda.mem_get_info(i)[0] / 1024**3}} for i in range(torch.cuda.device_count())]))'], text=True))
        assert len(hardware) >= 2, 'Select GPU T4 x2 before running this notebook.'
        assert hardware[0]['free_gib'] >= 10 and hardware[1]['free_gib'] >= 12, 'Insufficient GPU memory.'
        candidates = [p for p in Path('/kaggle/input').rglob('adapter_model.safetensors')
                      if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED_ADAPTER_SHA256]
        assert len(candidates) == 1, 'Attach the original Gated V2 notebook output. Exactly one matching checkpoint is required.'
        adapter_dir = candidates[0].parent
        adapter_config = json.loads((adapter_dir / 'adapter_config.json').read_text())
        assert adapter_config['base_model_name_or_path'] == 'Qwen/Qwen3.5-9B'
        assert adapter_config['peft_type'] == 'LORA'
        preflight = {{'hardware': hardware, 'adapter_sha256': EXPECTED_ADAPTER_SHA256,
            'adapter_config_sha256': hashlib.sha256((adapter_dir / 'adapter_config.json').read_bytes()).hexdigest()}}
        Path('/kaggle/working/generation-preflight.json').write_text(json.dumps(preflight, indent=2))
        print(json.dumps(preflight, indent=2))
    '''), cell("code", '''
        import shutil

        packages = list(Path('/kaggle/input').rglob('hotpot-runtime.zip'))
        root = Path('/kaggle/working/hotpot-runtime')
        root.mkdir(parents=True, exist_ok=True)
        if packages:
            assert len(packages) == 1, 'Expected one runtime archive.'
            assert hashlib.sha256(packages[0].read_bytes()).hexdigest() == EXPECTED_PACKAGE_SHA256, 'Package checksum mismatch.'
            with zipfile.ZipFile(packages[0]) as packed:
                for entry in packed.infolist():
                    assert (root / entry.filename).resolve().is_relative_to(root.resolve()), 'Unsafe archive path.'
                packed.extractall(root)
        else:
            manifests = list(Path('/kaggle/input').rglob('runtime-manifest.json'))
            assert len(manifests) == 1, 'Attach the private runtime dataset.'
            assert hashlib.sha256(manifests[0].read_bytes()).hexdigest() == EXPECTED_MANIFEST_SHA256, 'Manifest checksum mismatch.'
            source_root = manifests[0].parent
            for name in json.loads(manifests[0].read_text()):
                assert (root / name).resolve().is_relative_to(root.resolve()), 'Unsafe package path.'
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_root / name, target)
            shutil.copyfile(manifests[0], root / 'runtime-manifest.json')
        manifest = json.loads((root / 'runtime-manifest.json').read_text())
        for name, expected in manifest.items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, f'File checksum mismatch: {name}'
        requirements = []
        for name in ('requirements-qdrant.txt', 'requirements-api.txt', 'requirements-generation.txt'):
            requirements.extend(line.strip() for line in (root / name).read_text().splitlines()
                if line.strip() and not line.startswith(('#', '-r', 'torch==', 'pyarrow==')))
        # Keep Kaggle's CUDA-enabled PyTorch build.
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *dict.fromkeys(requirements)])
        os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_XET='1')
        print(f'Verified {len(manifest)} packaged files.')
    '''), cell("code", '''
        import yaml

        cfg = yaml.safe_load((root / 'configs/qdrant.hotpot.yaml').read_text())
        cfg['qdrant'] = {'path': '/kaggle/working/qdrant-local', 'exact': True}
        (root / 'configs/qdrant.kaggle.yaml').write_text(yaml.safe_dump(cfg))
        generation = yaml.safe_load((root / 'configs/generation.hotpot.yaml').read_text())
        generation['adapter_dir'] = str(adapter_dir)
        (root / 'configs/generation.kaggle.yaml').write_text(yaml.safe_dump(generation))
        subprocess.check_call([sys.executable, 'scripts/import_local_qdrant.py',
            '--config', 'configs/qdrant.kaggle.yaml'], cwd=root)
        print('Prepared file-backed Qdrant. Local mode uses exact search, not HNSW.')
    '''), cell("code", '''
        import urllib.request
        import urllib.error

        def api(path, body=None, timeout=300):
            data = None if body is None else json.dumps(body).encode()
            request = urllib.request.Request('http://127.0.0.1:8000' + path, data=data,
                headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)

        log_path = Path('/kaggle/working/generation-api.log')
        log = log_path.open('w')
        server = subprocess.Popen([sys.executable, 'scripts/serve_retrieval_api.py',
            '--config', 'configs/qdrant.kaggle.yaml', '--generation-config', 'configs/generation.kaggle.yaml'],
            cwd=root, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(log_path.read_text()[-6000:])
                try:
                    if api('/readyz', timeout=5)['status'] == 'ready':
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(2)
            else:
                raise TimeoutError('API startup exceeded 15 minutes. Inspect generation-api.log.')
            status = api('/v1/generation')
            assert status['ready'], json.dumps(status)
            sys.path.insert(0, str(root / 'src'))
            from posttrain.eval.metrics import exact_match, token_f1
            rows = json.loads((root / 'data/processed/hotpot_qdrant_v1/dev.json').read_text())[:3]
            results = []
            for row in rows:
                result = api('/v1/answer', {'question': row['question']})
                assert not result['abstained'], 'The model did not produce an answer.'
                for passage in result['passages']:
                    source = api(passage['source_url'])
                    assert source['index_fingerprint'] == result['index_fingerprint']
                    assert source['source'] == {k: v for k, v in passage.items() if k != 'rank'}
                results.append({'id': row['id'], 'question': row['question'], 'gold': row['answer'],
                    'em': exact_match(result['answer'], row['answer']), 'f1': token_f1(result['answer'], row['answer']),
                    'response': result})
                print(json.dumps({'question': row['question'], 'answer': result['answer'],
                    'sources': [p['title'] for p in result['passages']]}, ensure_ascii=False))
            report = {'scope': 'three reconstructed development questions; inference smoke only',
                'historical_experiment_reproduced': False, 'training_executed': False,
                'reserved_final_test_executed': False, 'retrieval_backend': 'file-backed Qdrant exact',
                'package_sha256': EXPECTED_PACKAGE_SHA256, 'preflight': preflight,
                'generation': status, 'corpus': api('/v1/corpus'), 'results': results}
            Path('/kaggle/working/generation-smoke.json').write_text(json.dumps(report, indent=2))
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.close()
        print('Generation checks complete. Review generation-smoke.json and generation-api.log.')
    ''')]
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    (output / "original-qwen-generation.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    source = '"""Original-adapter development inference smoke. No training or reserved final test."""\n\n'
    source += "\n\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    compile(source, "original-qwen-generation.py", "exec")
    (output / "original-qwen-generation.py").write_text(source, encoding="utf-8")
    report = {"package_sha256": archive_sha, "package_bytes": archive.stat().st_size,
              "file_count": len(files), "adapter_sha256": ADAPTER_SHA256, "notebook_cells": len(cells)}
    (output / "package-report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "scratch/kaggle-generation"))
    print(json.dumps(build(parser.parse_args().output), indent=2))
