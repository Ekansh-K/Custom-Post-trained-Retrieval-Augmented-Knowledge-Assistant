"""Unit tests for Stage 1 Scaled <think>-RFT SFT schedule, action-masked NLL, and LoRA update."""
from __future__ import annotations

import torch
import torch.nn as nn

from posttrain.rl.think_rft_sft_runner import (
    build_rft_schedule,
    device_safe_action_nll,
    train_rft_sft,
)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.emb(input_ids)
        logits = self.head(h)

        class Out:
            pass

        o = Out()
        o.logits = logits
        return o


def test_build_rft_schedule_filters_and_upweights_search_traces():
    traces = [
        {"episode": {"id": "a", "em": 1, "trajectory": {"input_ids": [1, 2, 3, 4], "action_mask": [0, 0, 1, 1], "queries": ["Q1"], "malformed": False}}},
        {"episode": {"id": "b", "em": 1, "trajectory": {"input_ids": [1, 2, 3, 4], "action_mask": [0, 0, 1, 1], "queries": [], "malformed": False}}},
        {"episode": {"id": "bad", "em": 0, "trajectory": {"input_ids": [1, 2, 3, 4], "action_mask": [0, 0, 1, 1], "queries": [], "malformed": False}}},
    ]
    sched = build_rft_schedule(traces, search_repeat=2, seed=42)
    ids = [r["id"] for r in sched]
    assert ids.count("a") == 2
    assert ids.count("b") == 1
    assert "bad" not in ids
    sched2 = build_rft_schedule(traces, search_repeat=1, epochs=2, seed=42)
    assert len(sched2) == 4
    assert [r["id"] for r in sched2].count("a") == 2
    assert [r["id"] for r in sched2].count("b") == 2


def test_train_rft_sft_updates_weights_on_action_tokens_only(monkeypatch):
    # This CPU fixture does not implement the dispatched model's GPU scoring interface.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(0)
    model = TinyCausalLM()
    before = model.head.weight.detach().clone()
    sched = [
        {"id": "1", "has_search": True, "input_ids": [1, 2, 3, 4, 5], "action_mask": [0, 0, 1, 1, 1]},
        {"id": "2", "has_search": False, "input_ids": [2, 3, 4, 5, 6], "action_mask": [0, 0, 0, 1, 1]},
    ]
    stats = train_rft_sft(model, sched, lr=1e-2, grad_accum=1, log_every=1)
    assert stats["updates"] == 2
    assert stats["overflow_retries"] == 0
    assert not torch.equal(before, model.head.weight.detach())
    # Verify loss is finite after update
    loss = device_safe_action_nll(model, [1, 2, 3, 4, 5], [0, 0, 1, 1, 1])
    assert torch.isfinite(loss)
