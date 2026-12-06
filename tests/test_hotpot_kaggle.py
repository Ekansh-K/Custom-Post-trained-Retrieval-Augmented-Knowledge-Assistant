import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import pytest


def module():
    spec = importlib.util.spec_from_file_location("hotpot_kaggle", "scripts/hotpot_kaggle.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_packaged_source_is_private_complete_and_compilable(tmp_path):
    builder = module()
    cfg = json.loads(Path("configs/hotpot_repair.json").read_text())
    metadata, digest = builder.build("test-owner", tmp_path, cfg)
    assert metadata["is_private"] is True
    assert metadata["id"] == "test-owner/ta-hotpot-repair-smoke"
    assert metadata["dataset_sources"] == []
    source = (tmp_path / "hotpot.py").read_text()
    compile(source, "hotpot.py", "exec")
    assert "data/eval/eval_examples.jsonl" not in source
    assert "data/eval/test_ids.json" not in source
    assert digest == json.loads((tmp_path / "source_record.json").read_text())["source_hash"]
    assert json.loads((tmp_path / "source_record.json").read_text())["config"]["runtime_env"]["USE_TF"] == '0'


def test_quota_json_can_follow_cli_upgrade_warning():
    data = module().json_response('Warning: outdated CLI\n[{"resource": "GPU", "remaining": "10.83h"}]')
    assert data[0]["remaining"] == "10.83h"


def test_external_data_load_checks_exact_bytes_before_training(tmp_path):
    builder = module()
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    data = {'train': [], 'dev': [], 'corpus': [{'text': 'frozen evidence'}]}
    build_dir = tmp_path / 'build'
    metadata, _ = builder.build('owner', build_dir, cfg, prepared_data=data,
                                 dataset_source='owner/private-input')
    record = json.loads((build_dir / 'source_record.json').read_text())
    payload = json.dumps(data, sort_keys=True).encode()
    assert hashlib.sha256(payload).hexdigest() == record['data_input']['sha256']
    assert metadata['dataset_sources'] == ['owner/private-input']
    mounted = tmp_path / 'mounted'
    mounted.mkdir()
    target = mounted / record['data_input']['filename']
    target.write_bytes(payload)
    source = (build_dir / 'hotpot.py').read_text()
    fragment = source[source.index('\nmatches = ') + 1:source.index('\ntry:\n')]
    namespace = {'Path': lambda path: mounted, 'hashlib': hashlib, 'json': json}
    exec(fragment, namespace)
    assert namespace['PREPARED_DATA'] == data
    target.write_bytes(payload + b' ')
    with pytest.raises(ValueError, match='checksum mismatch'):
        exec(fragment, namespace)


def test_diagnostic_profile_dispatches_the_frozen_weight_runner(tmp_path):
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg = {**cfg, **cfg['profiles']['tool-diagnosis'], 'profile': 'tool-diagnosis'}
    metadata, _ = module().build('owner', tmp_path, cfg)
    assert metadata['id'] == 'owner/ta-hotpot-repair-tool-diagnosis'
    assert '\n    from posttrain.rl.diagnose import run\n' in (tmp_path / 'hotpot.py').read_text()


def test_grounded_profile_dispatches_the_paired_training_runner(tmp_path):
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg = {**cfg, **cfg['profiles']['grounded-ablation'], 'profile': 'grounded-ablation'}
    assert cfg['ablation_steps'] == 128
    metadata, _ = module().build('owner', tmp_path, cfg)
    assert metadata['id'] == 'owner/ta-hotpot-repair-grounded-ablation'
    assert '\n    from posttrain.rl.grounded import run\n' in (tmp_path / 'hotpot.py').read_text()


def test_decision_profile_uses_the_same_runner_and_fixed_loss_mass(tmp_path):
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg = {**cfg, **cfg['profiles']['decision-weighting'], 'profile': 'decision-weighting'}
    metadata, _ = module().build('owner', tmp_path, cfg)
    assert metadata['id'] == 'owner/ta-hotpot-repair-decision-weighting'
    assert cfg['first_decision_mass'] == 0.5 and cfg['ablation_steps'] == 128
    assert '\n    from posttrain.rl.grounded import run\n' in (tmp_path / 'hotpot.py').read_text()


def test_packaged_modules_import_without_workspace_on_path(tmp_path):
    builder = module()
    for name in builder.FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((builder.ROOT / name).read_text())
    code = f"import sys; sys.path.insert(0, {str(tmp_path / 'src')!r}); from posttrain.rl.repair import run"
    subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path, check=True, capture_output=True)


def test_fresh_correction_profile_has_frozen_start_and_bounded_three_arm_updates(tmp_path):
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg = {**cfg, **cfg['profiles']['fresh-corrections'], 'profile': 'fresh-corrections'}
    from posttrain.rl.grounded import arm_specs
    assert list(arm_specs(cfg)) == ['ordinary', 'answer_repair', 'search_continuation']
    assert cfg['starting_adapter_name'] == 'weighted' and cfg['ablation_steps'] == 64
    metadata, _ = module().build('owner', tmp_path, cfg)
    assert metadata['is_private'] and 'src/posttrain/rl/corrections.py' in module().FILES


def test_reader_profile_reuses_frozen_diagnostic_and_disables_extra_probes(tmp_path):
    cfg = json.loads(Path('configs/hotpot_repair.json').read_text())
    cfg = {**cfg, **cfg['profiles']['reader-comparison'], 'profile': 'reader-comparison'}
    metadata, _ = module().build('owner', tmp_path, cfg)
    assert metadata['is_private'] and cfg['reader_comparison'] and cfg['train_probe_rows'] == 0
    assert cfg['reader_references'] == ['weighted', 'ordinary', 'sft192']
    assert '\n    from posttrain.rl.diagnose import run\n' in (tmp_path / 'hotpot.py').read_text()
