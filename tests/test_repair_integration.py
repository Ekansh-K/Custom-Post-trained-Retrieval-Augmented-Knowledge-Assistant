"""A real, network-free Transformers/PEFT rollout-update-save-reload check."""
import json

import pytest


def test_prepared_split_keeps_audit_labels_and_prior_ids_out(monkeypatch):
    datasets = pytest.importorskip('datasets')
    from posttrain.rl import repair

    rows = [{'id': str(i), 'question': f'question {i}', 'answer': f'secret {i}',
             'paragraphs': [{'title': str(i), 'text': f'evidence {i}'}]} for i in range(9)]
    monkeypatch.setattr(datasets, 'load_dataset', lambda *a, **kw: iter(rows))
    monkeypatch.setattr(repair, 'parse_example', lambda row: row)
    cfg = {'dataset_id': 'fake', 'dataset_config': 'fake', 'dataset_revision': 'pinned',
           'train_rows': 2, 'dev_rows': 2, 'audit_rows': 2, 'seed': 42}
    data = repair.prepare_data(cfg, ['0', '1'])
    used = {r['id'] for r in data['train'] + data['dev']}
    reserved = set(data['reserved_audit_ids'])
    assert len(used) == 4 and len(reserved) == 2
    assert not used & (reserved | {'0', '1'})
    assert {p['title'] for p in data['corpus']} == used | reserved
    assert data['data_hash'] == repair.fingerprint(data['train'] + data['dev'])
    assert data['excluded_ids'] == ['0', '1']
    assert not any(f'secret {i}' in json.dumps(data) for i in reserved)


@pytest.mark.parametrize('warmstart', [False, True])
def test_real_adapter_update_and_reload(tmp_path, warmstart):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("datasets")
    pytest.importorskip("bm25s")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from posttrain.rl.repair import fingerprint, run
    from posttrain.rl.audit import inspect

    torch.set_num_threads(1)
    torch.manual_seed(42)
    model_dir = tmp_path / "tiny-base"
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "[EOS]": 2,
        "yes": 3, "no": 4, "<search>": 5, "</search>": 6, "Ada": 7}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                 pad_token="[PAD]", eos_token="[EOS]")
    tok.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
    tok.save_pretrained(model_dir)
    base = GPT2LMHeadModel(GPT2Config(vocab_size=8, n_embd=16, n_layer=1,
        n_head=2, n_positions=512, eos_token_id=2, pad_token_id=1, bos_token_id=None))
    base.save_pretrained(model_dir)
    cfg = json.loads(open("configs/hotpot_repair.json").read())
    cfg.update(model_id=str(model_dir), modes=["search"], max_updates=1, max_attempts=24,
        max_context=256, max_prompt_tokens=256, max_new_tokens=4, passage_tokens=8,
        max_observation_tokens=8, k=1, lora_targets=["c_attn"], lora_r=2)
    row = {"id": "train1", "question": "Ada yes?", "answer": "yes", "gold_titles": ["Ada"]}
    data = {"train": [row], "dev": [{**row, "id": "dev1", "question": "Ada no?"}],
        "corpus": [{"doc_id": "Ada", "title": "Ada", "text": "Ada yes no"}]}
    if warmstart:
        cfg['warmstart_steps'] = 1
        cfg['sft_control_steps'] = 1
        row.update(question='Other', supporting_facts=[{'title':'Ada','sent_id':0}],
                   paragraphs=[{'title':'Ada','sentences':['Ada yes no']}])
        data['corpus'].append({'doc_id':'Other','title':'Other','text':'no'})
    data["data_hash"] = fingerprint(data["train"] + data["dev"])
    output = tmp_path / "run"
    result = run(cfg, str(output), ["reserved-test-id"], prepared_data=data)["search"]
    assert result["updates"] == 1
    assert result["adapter_changed"]
    assert result["exact_reload"] and result["same_reload_outputs"]
    assert result["mechanics_passed"] and not result["performance_claim"]
    if warmstart:
        assert result['warmstart']['steps'] == 1
        assert result['warmstart']['traces_with_search'] == 1
        assert result['sft_control']['initial_adapter_hash'] == result['initial_adapter_hash']
        assert result['sft_control']['steps'] == 1
        assert not result['sft_control']['compute_matched']
        # Adding the control must not change the sampled RL trajectory or its adapter.
        from safetensors.torch import load_file
        without_control = tmp_path / 'without-control'
        run({**cfg, 'sft_control_steps': 0}, str(without_control), ['reserved-test-id'], prepared_data=data)
        assert (output / 'search/groups.jsonl').read_bytes() == (without_control / 'search/groups.jsonl').read_bytes()
        with_weights = load_file(output / 'search/adapter/adapter_model.safetensors')
        without_weights = load_file(without_control / 'search/adapter/adapter_model.safetensors')
        assert all(torch.equal(v, without_weights[k]) for k, v in with_weights.items())
    groups = [json.loads(line) for line in (output / "search/groups.jsonl").read_text().splitlines()]
    assert any(g.get("grad_norm", 0) > 0 for g in groups)
    assert inspect(output)["modes"]["search"]["updates"] == 1
    if warmstart:
        assert inspect(output)['modes']['search']['sft_control']['verified_adapter_changed']
    for group in groups:
        if "old_logprobs" in group:
            for ep, probs in zip(group["episodes"], group["old_logprobs"]):
                assert sum(ep["action_mask"]) == len(probs)
    groups[0]["rewards"][0] = 99
    (output / "search/groups.jsonl").write_text('\n'.join(json.dumps(g) for g in groups))
    with pytest.raises(ValueError, match="recomputed rewards"):
        inspect(output)
