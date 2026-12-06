#!/usr/bin/env python3
"""Freeze a verified parent and optional paired training demonstrations."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from safetensors.torch import load_file
from posttrain.rl.repair import state_hash, write_json


def read(path):
    return json.loads(path.read_text())


def verified_parent(parent_dir):
    parent_dir = Path(parent_dir)
    parent_root = parent_dir / 'outputs/hotpot-results'
    submission = read(parent_dir / 'submission.json')
    inputs = read(parent_dir / 'input_record.json')
    source = ast.parse((parent_dir / 'build/hotpot.py').read_text())
    frozen = {n.targets[0].id: ast.literal_eval(n.value) for n in source.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in {'CONFIG', 'SOURCES', 'EXCLUDED_IDS'}}
    if not all((parent_dir / 'outputs/hotpot-code' / name).read_text() == value for name, value in frozen['SOURCES'].items()):
        raise ValueError('Parent returned source differs from submitted source')
    data = read(parent_root / 'data.json')
    if hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() != inputs['sha256']:
        raise ValueError('Parent data differs from its frozen input')
    if read(parent_root / 'manifest.json')['config'] != frozen['CONFIG']:
        raise ValueError('Parent manifest differs from frozen source')
    config = {k: v for k, v in frozen['CONFIG'].items() if k != 'source_hash'}
    digest = hashlib.sha256(json.dumps({'sources': frozen['SOURCES'], 'config': config,
        'excluded_ids': sorted(frozen['EXCLUDED_IDS']), 'prepared_data': data,
        'dataset_source': inputs['dataset']}, sort_keys=True).encode()).hexdigest()
    if digest != submission['source_hash']:
        raise ValueError('Parent source digest differs')
    return data, frozen, submission


def copy_adapter(upload, folder, name):
    spec = {'name': name}
    for key, file in [('weights', 'adapter_model.safetensors'), ('adapter_config', 'adapter_config.json')]:
        original = folder / file
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        filename = key + '-' + digest[:16] + original.suffix
        shutil.copyfile(original, upload / filename)
        spec[key] = {'filename': filename, 'sha256': digest}
    tensors = load_file(folder / 'adapter_model.safetensors')
    tensors = {k.replace('.lora_A.', '.lora_A.default.').replace('.lora_B.', '.lora_B.default.'): v for k, v in tensors.items()}
    spec['state_hash'] = state_hash(tensors)
    return spec


def prepare(parent_dir, directory, owner, *, grounded=False):
    parent_dir, directory = Path(parent_dir), Path(directory)
    if (directory / 'data.json').exists() or (directory / 'submission.json').exists():
        raise FileExistsError('Use a fresh diagnostic directory')
    data, frozen, submission = verified_parent(parent_dir)
    parent_root = parent_dir / 'outputs/hotpot-results'
    if not read(parent_root / 'completed.json')['mechanics_passed']:
        raise ValueError('Parent verification did not finish')
    upload = directory / 'upload'
    upload.mkdir(parents=True)
    adapters, evaluations = [], {}
    for name, folder, predictions in [('sft128', 'warmstart_adapter', 'baseline.json'),
            ('rl62', 'adapter', 'after.json'), ('sft192', 'sft_control/warmstart_adapter', 'sft_control/after.json')]:
        arm = parent_root / 'search'
        adapters.append(copy_adapter(upload, arm / folder, name))
        evaluations[name] = read(arm / predictions)
    data['diagnostic_parent'] = {'source_hash': submission['source_hash'],
        'kernel': submission['kernel'], 'version': submission['version'],
        'config': frozen['CONFIG'], 'evidence_packs': read(parent_root / 'search/evidence_packs.json'),
        'adapters': adapters, 'evaluations': evaluations}
    if grounded:
        from transformers import AutoTokenizer
        from posttrain.rl.diagnose import frozen_retrieval
        from posttrain.rl.grounded import curate
        from posttrain.rl.repair import make_environment
        from posttrain.rl.trajectory import supervised_search_trace

        tok = AutoTokenizer.from_pretrained(parent_root / 'search/adapter', local_files_only=True)
        fallback, _ = make_environment(data, frozen['CONFIG'], tok)
        retrieve, _ = frozen_retrieval(data['diagnostic_parent'], data['corpus'], tok, frozen['CONFIG'], fallback)
        cache = {}
        def recorded(query):
            if query not in cache:
                cache[query] = retrieve(query)
            return cache[query]
        originals = read(parent_root / 'search/supervised_traces.json')
        by_id = {r['id']: r for r in data['train']}
        for item in originals:
            row = by_id[item['id']]
            trace = supervised_search_trace(tok, row, data['diagnostic_parent']['evidence_packs'][row['id']], recorded, frozen['CONFIG'])
            if trace is None or trace.to_dict() != item['trajectory']:
                raise ValueError('Original training demonstration does not reproduce')
        study = curate(tok, data['train'], originals, data['diagnostic_parent']['evidence_packs'], recorded,
                       data['corpus'], frozen['CONFIG'])
        if not any(p['changed'] for p in study['pairs']):
            raise ValueError('Grounding did not change any paired demonstration')
        study.update(original_demonstrations=originals, training_query_cache=cache,
            selection='All eligible paired training questions, no development labels used for selection',
            effect='Query rewriting within a common eligible subset; does not estimate filtering the original full pool')
        data['grounded_ablation'] = study
    payload = json.dumps(data, sort_keys=True).encode()
    checksum = hashlib.sha256(payload).hexdigest()
    filename = 'hotpot-data-' + checksum[:12] + '.json'
    (upload / filename).write_bytes(payload)
    write_json(directory / 'data.json', data)
    dataset = owner + ('/ta-hotpot-grounded-input-' if grounded else '/ta-hotpot-tool-input-') + checksum[:12]
    write_json(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'Private Hotpot ' + ('Grounded Ablation' if grounded else 'Tool Diagnosis') + ' Input',
        'licenses': [{'name': 'other'}],
        'description': 'Private development experiment input from ' + submission['kernel'] + ' version ' + str(submission['version'])
        + '. Original authors retain source rights. HotpotQA train data: https://hotpotqa.github.io/ '
        + 'and https://huggingface.co/datasets/hotpotqa/hotpot_qa . Qwen2.5-0.5B-Instruct base: '
        + 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct . Contains verified user-trained LoRA adapters, '
        + '256 train and 128 development examples, fixed corpus, and prior development trajectories. '
        + 'Reserved audit questions/answers and original final questions/answers are absent.'})
    record = {'dataset': dataset, 'filename': filename, 'sha256': checksum, 'private': True,
        'bytes': len(payload), 'data_hash': data['data_hash'], 'adapters': adapters,
        'parent_source_hash': submission['source_hash']}
    write_json(directory / 'input_record.json', record)
    return record


def prepare_weighted(parent_dir, directory, owner):
    """Package the audited weighted adapter and unchanged train/dev split."""
    parent_dir, directory = Path(parent_dir), Path(directory)
    if directory.exists():
        raise FileExistsError('Use a fresh correction experiment directory')
    data, frozen, submission = verified_parent(parent_dir)
    root = parent_dir / 'outputs/hotpot-results'
    review = read(parent_dir / 'verified-review.json')
    if review['source_hash'] != submission['source_hash'] or not review['arms']['decision']['exact_reload_outputs']:
        raise ValueError('Weighted checkpoint lacks an accepted independent review')
    upload = directory / 'upload'
    upload.mkdir(parents=True)
    spec = copy_adapter(upload, root / 'decision/adapter', 'weighted')
    if spec['state_hash'] != review['arms']['decision']['final_hash']:
        raise ValueError('Weighted adapter changed after review')
    parent = data['diagnostic_parent']
    parent.update(source_hash=submission['source_hash'], kernel=submission['kernel'],
                  version=submission['version'], config=frozen['CONFIG'], adapters=[spec])
    parent['evaluations']['weighted'] = read(root / 'decision_after.json')
    data['correction_parent'] = {'source_hash': submission['source_hash'], 'state_hash': spec['state_hash'],
        'selection': 'Fresh greedy training rollouts, no development labels used to select corrections.'}
    payload = json.dumps(data, sort_keys=True).encode()
    sha = hashlib.sha256(payload).hexdigest()
    filename = 'hotpot-data-' + sha[:12] + '.json'
    dataset = owner + '/ta-hotpot-correction-input-' + sha[:12]
    (upload / filename).write_bytes(payload)
    write_json(directory / 'data.json', data)
    write_json(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'Private Hotpot Fresh Correction Input',
        'licenses': [{'name': 'other'}], 'description':
        'Private user-trained weighted LoRA checkpoint, frozen training and development data, '
        'fixed public-context corpus and verified parent records. No reserved questions or answer labels. '
        'Source rights remain with authors. HotpotQA: https://hotpotqa.github.io/ '
        'Base model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct'})
    record = {'dataset': dataset, 'filename': filename, 'sha256': sha, 'private': True,
        'bytes': len(payload), 'data_hash': data['data_hash'], 'adapters': [spec],
        'parent_source_hash': submission['source_hash']}
    write_json(directory / 'input_record.json', record)
    write_json(directory / 'parent_record.json', {'parent_directory': str(parent_dir.resolve()),
        'parent_source_hash': submission['source_hash'], 'kernel': submission['kernel'], 'version': submission['version']})
    return record


def prepare_readers(parent_dir, directory, owner, reference_dir, diagnostic_dir):
    """Five verified adapters with common reader evidence and prior replay records."""
    parent_dir, directory = Path(parent_dir), Path(directory)
    reference_dir, diagnostic_dir = Path(reference_dir), Path(diagnostic_dir)
    if directory.exists():
        raise FileExistsError('Use a fresh reader comparison directory')
    fresh, frozen, submission = verified_parent(parent_dir)
    original, _, original_submission = verified_parent(reference_dir)
    historical, _, historical_submission = verified_parent(diagnostic_dir)
    # Check the full question payload and corpus, not only their declared hashes.
    for previous in [original, historical]:
        if any(fresh[k] != previous[k] for k in ['train', 'dev', 'corpus', 'data_hash', 'excluded_ids', 'reserved_audit_ids']):
            raise ValueError('Reader checkpoints have different data or exclusions')
    audited = read(parent_dir / 'verified-review.json')
    old_audit = read(diagnostic_dir / 'verified-review.json')
    if audited['source_hash'] != submission['source_hash'] or old_audit['source_hash'] != historical_submission['source_hash']:
        raise ValueError('Missing accepted parent audits')
    upload = directory / 'upload'
    upload.mkdir(parents=True)
    root = parent_dir / 'outputs/hotpot-results'
    adapters, evaluations = [], {}
    for name in ['weighted', 'ordinary', 'answer_repair', 'search_continuation']:
        folder = root / ('starting_adapter' if name == 'weighted' else name + '/adapter')
        spec = copy_adapter(upload, folder, name)
        expected = (fresh['diagnostic_parent']['adapters'][0]['state_hash'] if name == 'weighted'
                    else audited['arms'][name]['final_hash'])
        if spec['state_hash'] != expected:
            raise ValueError('An accepted correction checkpoint changed')
        spec['source_hash'] = submission['source_hash']
        adapters.append(spec)
        evaluations[name] = read(root / ('baseline.json' if name == 'weighted' else name + '_after.json'))
    spec = copy_adapter(upload, reference_dir / 'outputs/hotpot-results/search/sft_control/warmstart_adapter', 'sft192')
    old_spec = next(s for s in historical['diagnostic_parent']['adapters'] if s['name'] == 'sft192')
    if any(spec[k] != old_spec[k] for k in ['weights', 'adapter_config', 'state_hash']):
        raise ValueError('Earlier SFT192 adapter differs from the verified diagnostic')
    spec['source_hash'] = original_submission['source_hash']
    adapters.append(spec)
    evaluations['sft192'] = read(reference_dir / 'outputs/hotpot-results/search/sft_control/after.json')
    packs = fresh['diagnostic_parent']['evidence_packs']
    if packs != historical['diagnostic_parent']['evidence_packs']:
        raise ValueError('Historical reader evidence differs')
    keys = ['train', 'dev', 'corpus', 'split', 'data_hash', 'excluded_ids', 'reserved_audit_ids']
    data = {k: fresh[k] for k in keys}
    data['diagnostic_parent'] = {'source_hash': submission['source_hash'], 'kernel': submission['kernel'],
        'version': submission['version'], 'config': frozen['CONFIG'], 'adapters': adapters,
        'evaluations': evaluations, 'evidence_packs': packs}
    data['reader_replay_reference'] = {'sft192': {kind: read(diagnostic_dir / 'outputs/hotpot-results/sft192' / (kind + '.json'))
        for kind in ['reader_fixed', 'reader_gold']}}
    sha = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    filename = 'hotpot-data-' + sha[:12] + '.json'
    dataset = owner + '/ta-hotpot-reader-input-' + sha[:12]
    (upload / filename).write_bytes(json.dumps(data, sort_keys=True).encode())
    write_json(directory / 'data.json', data)
    write_json(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'Private Hotpot Frozen Reader Comparison Input',
        'licenses': [{'name': 'other'}], 'description': 'Five verified user-trained Qwen2.5-0.5B LoRA checkpoints, '
        'frozen train/dev questions, public context corpus and previous development outputs. '
        'No reserved question or answer labels. Source rights remain with authors. '
        'HotpotQA: https://hotpotqa.github.io/ Base: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct'})
    record = {'dataset': dataset, 'filename': filename, 'sha256': sha, 'private': True,
        'bytes': (upload / filename).stat().st_size, 'data_hash': data['data_hash'], 'adapters': adapters,
        'parent_source_hash': submission['source_hash']}
    write_json(directory / 'input_record.json', record)
    write_json(directory / 'parent_record.json', {'fresh_parent': str(parent_dir.resolve()),
        'reference_parent': str(reference_dir.resolve()), 'historical_diagnostic': str(diagnostic_dir.resolve()),
        'source_hashes': [s['source_hash'] for s in [submission, original_submission, historical_submission]]})
    return record


def prepare_prompts(parent_dir, directory, owner):
    """Reuse the verified reader comparison's adapters, natural histories and packs."""
    parent_dir, directory = Path(parent_dir), Path(directory)
    if directory.exists():
        raise FileExistsError('Use a fresh prompt comparison directory')
    data, frozen, submission = verified_parent(parent_dir)
    audited = read(parent_dir / 'verified-review.json')
    if (audited['source_hash'] != submission['source_hash'] or audited['training_updates'] != 0
            or not audited['shared_reader_inputs_verified']):
        raise ValueError('Missing verified frozen-reader parent')
    upload = directory / 'upload'
    upload.mkdir(parents=True)
    root = parent_dir / 'outputs/hotpot-results'
    for spec in data['diagnostic_parent']['adapters']:
        if audited['checkpoints'][spec['name']]['unchanged_adapter_hash'] != spec['state_hash']:
            raise ValueError('Parent adapter state differs from its review')
        for key in ['weights', 'adapter_config']:
            original = parent_dir / 'upload' / spec[key]['filename']
            if hashlib.sha256(original.read_bytes()).hexdigest() != spec[key]['sha256']:
                raise ValueError('Parent adapter input changed')
            shutil.copyfile(original, upload / original.name)
        data['diagnostic_parent']['evaluations'][spec['name']] = read(root / spec['name'] / 'natural.json')
    data.pop('reader_replay_reference', None)
    data['diagnostic_parent'].update(source_hash=submission['source_hash'], kernel=submission['kernel'],
                                    version=submission['version'], config=frozen['CONFIG'])
    payload = json.dumps(data, sort_keys=True).encode()
    sha = hashlib.sha256(payload).hexdigest()
    filename = 'hotpot-data-' + sha[:12] + '.json'
    dataset = owner + '/ta-hotpot-prompt-input-' + sha[:12]
    (upload / filename).write_bytes(payload)
    write_json(directory / 'data.json', data)
    write_json(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'Private Hotpot Frozen Prompt Input',
        'licenses': [{'name': 'other'}], 'description': 'Five verified user-trained Qwen2.5-0.5B LoRA adapters, '
        'frozen train/dev data and public context corpus, prior natural development histories. '
        'Reserved question and answer labels absent. Source rights remain with authors. '
        'HotpotQA: https://hotpotqa.github.io/ Base: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct'})
    record = {'dataset': dataset, 'filename': filename, 'sha256': sha, 'private': True,
        'bytes': len(payload), 'data_hash': data['data_hash'], 'adapters': data['diagnostic_parent']['adapters'],
        'parent_source_hash': submission['source_hash']}
    write_json(directory / 'input_record.json', record)
    write_json(directory / 'parent_record.json', {'parent_directory': str(parent_dir.resolve()),
        'parent_source_hash': submission['source_hash'], 'kernel': submission['kernel'], 'version': submission['version']})
    return record


def prepare_evidence(parent_dir, directory, owner, *, documents=False):
    """Freeze fresh question IDs and public contexts before any model inference."""
    import random
    from datasets import load_dataset
    from posttrain.data.hotpot import parse_example
    from posttrain.eval.metrics import normalize_answer
    from posttrain.rl.repair import fingerprint

    parent_dir, directory = Path(parent_dir), Path(directory)
    if directory.exists():
        raise FileExistsError('Use a fresh evidence-selection directory')
    previous, frozen, submission = verified_parent(parent_dir)
    audit = read(parent_dir / 'verified-review.json')
    if (audit['source_hash'] != submission['source_hash'] or audit['training_updates'] != 0
            or not (audit['fresh_base_reload_exact'] if documents else audit['shared_production_inputs_verified'])):
        raise ValueError('Missing verified frozen parent')
    spec = (previous['evidence_parent']['adapter'] if documents else
            next(s for s in previous['diagnostic_parent']['adapters'] if s['name'] == 'sft192'))
    verified_state = audit['unchanged_adapter_hash'] if documents else audit['checkpoints']['sft192']['unchanged_adapter_hash']
    if verified_state != spec['state_hash']:
        raise ValueError('Verified SFT192 state differs')
    excluded, reserved, question_hashes = set(), set(), set()
    history = []
    files=set(parent_dir.parent.glob('*/data.json'))|set(parent_dir.parent.glob('*/outputs/hotpot-results/data.json'))
    for file in sorted(files):
        old = read(file)
        excluded.update(old.get('excluded_ids', []))
        reserved.update(old.get('reserved_audit_ids', []))
        question_hashes.update(old.get('excluded_question_hashes', []))
        for row in old.get('train', []) + old.get('dev', []):
            excluded.add(row['id'])
            question_hashes.add(fingerprint(normalize_answer(row['question'])))
        history.append({'path': str(file), 'sha256': fingerprint(old)})
    for name in ['eval_ids.json', 'test_ids.json']:
        excluded.update(read(Path('data/eval') / name))
    excluded.update(reserved)
    cfg = frozen['CONFIG']
    raw = load_dataset(cfg['dataset_id'], cfg['dataset_config'], revision=cfg['dataset_revision'],
                       split='train', streaming=True)
    fresh, seen, seen_questions = [], set(), set()
    iterator = iter(raw)
    try:
        for raw_row in iterator:
            row = parse_example(raw_row)
            qhash = fingerprint(normalize_answer(row['question']))
            if row['id'] in excluded or row['id'] in seen or qhash in question_hashes or qhash in seen_questions:
                continue
            fresh.append(row); seen.add(row['id']); seen_questions.add(qhash)
            if len(fresh) == 128: break
    finally:
        iterator.close()
    del iterator, raw
    if len(fresh) != 128: raise ValueError('Insufficient fresh disjoint questions')
    shuffle_seed = 2042 if documents else 1042
    random.Random(shuffle_seed).shuffle(fresh)
    corpus = {p['title']: p for p in previous['corpus']}
    conflicts = 0
    for row in fresh:
        for para in row['paragraphs']:
            if para['title'] in corpus and para['text'] != corpus[para['title']]['text']:
                conflicts += 1
            corpus.setdefault(para['title'], {'doc_id': para['title'], 'title': para['title'], 'text': para['text']})
    data = {'train': [], 'dev': fresh, 'data_hash': fingerprint(fresh), 'corpus': list(corpus.values()),
        'excluded_ids': sorted(excluded), 'reserved_audit_ids': sorted(reserved),
        'excluded_question_hashes': sorted(question_hashes),
        'split': 'First128 unseen pinned Hotpot train questions, no annotation/answer filtering, shuffle seed'+str(shuffle_seed),
        'shuffle_seed': shuffle_seed,
        'evidence_parent': {'source_hash': submission['source_hash'], 'kernel': submission['kernel'],
            'version': submission['version'], 'adapter': spec, 'original_corpus_hash': fingerprint(previous['corpus']),
            'original_corpus_documents': len(previous['corpus']), 'fresh_context_title_conflicts': conflicts},
        'split_provenance': history}
    upload = directory / 'upload';upload.mkdir(parents=True)
    for key in ['weights', 'adapter_config']:
        source = parent_dir / 'upload' / spec[key]['filename']
        if hashlib.sha256(source.read_bytes()).hexdigest() != spec[key]['sha256']:
            raise ValueError('SFT192 adapter input changed')
        shutil.copyfile(source, upload / source.name)
    payload = json.dumps(data, sort_keys=True).encode(); sha = hashlib.sha256(payload).hexdigest()
    filename = 'hotpot-data-' + sha[:12] + '.json'
    dataset = owner + ('/ta-hotpot-document-input-' if documents else '/ta-hotpot-evidence-input-') + sha[:12]
    (upload / filename).write_bytes(payload)
    write_json(directory / 'data.json', data)
    write_json(upload / 'dataset-metadata.json', {'id': dataset, 'title': 'Private Hotpot Fresh Evidence Selection Input',
        'licenses': [{'name': 'other'}], 'description': 'Verified user-trained SFT192 Qwen2.5-0.5B adapter, '
        '128 fresh development questions, frozen augmented public-context corpus. Reserved question/answer labels absent. '
        'Source rights remain with authors. HotpotQA: https://hotpotqa.github.io/ '
        'Base: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct'})
    record = {'dataset': dataset, 'filename': filename, 'sha256': sha, 'private': True,
        'bytes': len(payload), 'data_hash': data['data_hash'], 'adapter': spec,
        'parent_source_hash': submission['source_hash'], 'fresh_questions': len(fresh),
        'corpus_documents': len(corpus), 'past_question_ids_excluded': len(excluded),
        'past_question_hashes_excluded': len(question_hashes)}
    write_json(directory / 'input_record.json', record)
    write_json(directory / 'parent_record.json', {'parent_directory': str(parent_dir.resolve()),
        'parent_source_hash': submission['source_hash'], 'kernel': submission['kernel'], 'version': submission['version']})
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='scratch/hotpot-repair/controlled-pilot-v2')
    parser.add_argument('--directory', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--grounded', action='store_true', help='Add frozen training-only paired demonstrations')
    parser.add_argument('--weighted-parent', action='store_true', help='Use the audited decision-weighting checkpoint')
    parser.add_argument('--readers', action='store_true', help='Package five frozen checkpoints for identical-evidence comparison')
    parser.add_argument('--evidence', action='store_true', help='Freeze fresh development questions and verified SFT192 for evidence packing')
    parser.add_argument('--documents', action='store_true', help='Freeze another fresh split from the verified evidence-selection parent')
    parser.add_argument('--prompts', action='store_true', help='Package the verified reader parent for production prompt comparison')
    parser.add_argument('--reference-parent', default='scratch/hotpot-repair/controlled-pilot-v2')
    parser.add_argument('--historical-diagnostic', default='scratch/hotpot-repair/tool-diagnosis-v2')
    args = parser.parse_args()
    record = (prepare_evidence(args.parent, args.directory, args.owner, documents=True) if args.documents else
              prepare_evidence(args.parent, args.directory, args.owner) if args.evidence else
              prepare_prompts(args.parent, args.directory, args.owner) if args.prompts else
              prepare_readers(args.parent, args.directory, args.owner, args.reference_parent, args.historical_diagnostic)
              if args.readers else prepare_weighted(args.parent, args.directory, args.owner) if args.weighted_parent else
              prepare(args.parent, args.directory, args.owner, grounded=args.grounded))
    print(json.dumps(record, indent=2))
