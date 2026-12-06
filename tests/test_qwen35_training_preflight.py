"""Exercise hybrid attention backward, action masking, and adapter persistence."""
from copy import deepcopy

import pytest
import torch
hybrid = pytest.importorskip('transformers.models.qwen3_5.modeling_qwen3_5')
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from posttrain.rl.training_preflight import (
    action_backward, action_positions, attach_adapter, base_hash, memory_trace, selected_action_scores,
)


def tiny_model():
    torch.set_num_threads(1); torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, layer_types=['linear_attention','full_attention'],
        linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1, linear_num_value_heads=2,
        max_position_embeddings=128, pad_token_id=1, eos_token_id=2, tie_word_embeddings=True,
        rope_parameters={'rope_type':'default','rope_theta':10000.,'partial_rotary_factor':.5,'mrope_section':[1,1,0]})
    return Qwen3_5ForCausalLM(cfg).eval()


def test_selected_projection_preserves_loss_and_hybrid_adapter_gradients():
    model=tiny_model(); before=base_hash(model)
    trace={'input_ids':[3,4,5,6,7,8,9,10], 'action_mask':[0,0,1,1,0,0,1,1]}
    ids=torch.tensor([trace['input_ids']]); positions=action_positions(trace)
    logits=model(ids,use_cache=False).logits[0]
    expected=-torch.nn.functional.cross_entropy(logits[positions].float(),ids[0,torch.tensor(positions)+1],reduction='none')
    actual,_=selected_action_scores(model,trace)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    model=attach_adapter(model,2); model.train()
    assert base_hash(model)==before
    loss=-selected_action_scores(model,trace)[0].mean(); loss.backward()
    for group in ['self_attn','linear_attn','mlp']:
        assert any(group in n and p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if 'lora_' in n)
    assert all(p.grad is None for n,p in model.named_parameters() if 'lora_' not in n)
    padded=memory_trace(trace,40)
    assert len(padded['input_ids'])==40 and sum(padded['action_mask'])==4
    assert action_positions(padded)==[p+32 for p in positions]
    assert not any(padded['action_mask'][:32])
    changed=deepcopy(trace); changed['action_mask'][0]=1
    with pytest.raises(ValueError,match='mask'): selected_action_scores(model,changed)
    # PEFT unload can leave peft_config on the plain Transformers model.
    assert base_hash(model.unload()) == before


def test_projection_keeps_indices_independent_of_the_dispatch_root(monkeypatch):
    model=tiny_model()
    original=model.forward
    def dispatched(*args,**kwargs):
        # A tensor kwarg would be moved to the root GPU, even when the final
        # hidden state lives on another GPU. Python index lists are not moved.
        assert isinstance(kwargs['logits_to_keep'],list)
        return original(*args,**kwargs)
    monkeypatch.setattr(model,'forward',dispatched)
    trace={'input_ids':[3,4,5,6], 'action_mask':[0,0,1,1]}
    scores,_=selected_action_scores(model,trace)
    assert scores.shape==(2,) and torch.isfinite(scores).all()


def test_amp_retries_same_trace_without_advancing_adam_or_rng(monkeypatch):
    from posttrain.rl import training_preflight as training

    model = attach_adapter(tiny_model(), 2)
    reference = deepcopy(model)
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    reference_optimizer = torch.optim.AdamW([p for p in reference.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler('cpu', init_scale=128.)
    parameter = next(p for n, p in model.named_parameters() if 'lora_B' in n)
    hook = parameter.register_hook(lambda g: torch.full_like(g, float('inf')) if scaler.get_scale() > 64 else g)
    trace = {'input_ids': [3, 4, 5, 6], 'action_mask': [0, 0, 1, 1]}
    draws = []
    original = training.selected_action_scores
    def observed(m, t):
        assert t is trace
        draws.append(torch.rand(1).item())
        return original(m, t)
    monkeypatch.setattr(training, 'selected_action_scores', observed)
    events = []
    values, loss, report, attempts = action_backward(model, trace, optimizer, scaler, on_overflow=events.append)
    hook.remove()
    assert len(draws) == 2 and draws[0] == draws[1]
    assert events == attempts and len(attempts) == 1 and attempts[0]['scale'] == 128
    assert scaler.get_scale() == 64 and torch.isfinite(loss) and report
    assert len(values) == 2 and optimizer.state == {}
    assert all(torch.equal(p, initial[n]) for n, p in model.named_parameters())
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
    scaler.step(optimizer)
    scaler.update()
    assert all(int(s['step']) == 1 for s in optimizer.state.values())
    reference_loss = -original(reference, trace)[0].mean()
    reference_loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad], 1.)
    reference_optimizer.step()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_persistent_amp_overflow_stops_with_unchanged_weights_and_no_adam_step():
    model = attach_adapter(tiny_model(), 2)
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler('cpu', init_scale=128.)
    parameter = next(p for n, p in model.named_parameters() if 'lora_B' in n)
    hook = parameter.register_hook(lambda g: torch.full_like(g, float('inf')))
    trace = {'input_ids': [3, 4, 5, 6], 'action_mask': [0, 0, 1, 1]}
    events = []
    with pytest.raises(FloatingPointError, match='retry bound exhausted'):
        action_backward(model, trace, optimizer, scaler, max_retries=1, on_overflow=events.append)
    hook.remove()
    assert [e['will_retry'] for e in events] == [True, False]
    assert [e['scale'] for e in events] == [128, 64]
    assert optimizer.state == {} and all(p.grad is None for p in model.parameters())
    assert all(torch.equal(p, initial[n]) for n, p in model.named_parameters())

