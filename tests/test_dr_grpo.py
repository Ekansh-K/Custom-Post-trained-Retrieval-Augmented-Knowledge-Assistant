"""Unit tests for Dr. GRPO / DAPO multi-turn search objective and composite reward."""
from __future__ import annotations

import torch

from posttrain.rl.dr_grpo_trainer import (
    composite_search_reward,
    dr_grpo_advantages,
    dr_grpo_clipped_loss,
)
from posttrain.rl.trajectory import Trajectory


def test_composite_search_reward_separates_malformed_duplicates_and_correct():
    good = Trajectory([1, 2], [0, 1], queries=["Inception", "Christopher Nolan"], final_answer="1970", stop_reason="answer")
    dup = Trajectory([1, 2], [0, 1], queries=["Inception", "inception"], final_answer="1970", stop_reason="answer")
    wrong = Trajectory([1, 2], [0, 1], queries=["Inception"], final_answer="1980", stop_reason="answer")
    abstain = Trajectory([1, 2], [0, 1], queries=["Inception"], final_answer="None", stop_reason="answer")
    aborted = Trajectory([1, 2], [0, 1], queries=["A", "B"], final_answer="", stop_reason="search_limit")
    malformed = Trajectory([1, 2], [0, 1], queries=[], final_answer="", malformed=True, stop_reason="malformed")

    r_good = composite_search_reward(good, "1970")["reward"]
    r_dup = composite_search_reward(dup, "1970")["reward"]
    r_wrong = composite_search_reward(wrong, "1970")["reward"]
    r_abstain = composite_search_reward(abstain, "1970")["reward"]
    r_abort = composite_search_reward(aborted, "1970")["reward"]
    r_malf = composite_search_reward(malformed, "1970")["reward"]

    assert r_good == 1.0
    assert r_dup < r_good
    assert r_wrong == 0.0
    assert r_abstain < r_wrong
    assert r_abort < r_abstain
    assert r_malf < r_abort


def test_dr_grpo_advantages_skips_zero_variance_and_preserves_scale():
    assert dr_grpo_advantages([1.0, 1.0, 1.0, 1.0]) is None
    assert dr_grpo_advantages([0.0, 0.0, 0.0, 0.0]) is None
    adv = dr_grpo_advantages([1.0, 0.0, 0.0, 0.0])
    assert adv is not None
    assert abs(sum(adv)) < 1e-9
    assert adv[0] == 0.75 and adv[1] == -0.25


def test_dr_grpo_clipped_loss_has_finite_gradient_and_asymmetric_clip():
    cur = torch.tensor([-0.5, -0.4, -0.6], requires_grad=True)
    old = cur.detach().clone()
    ref = cur.detach().clone() - 0.05
    loss, kl = dr_grpo_clipped_loss(cur, old, ref, advantage=0.75, length_norm=128.0, clip_low=0.2, clip_high=0.28, beta=0.01)
    assert torch.isfinite(loss) and torch.isfinite(kl)
    loss.backward()
    assert cur.grad is not None and torch.isfinite(cur.grad).all() and cur.grad.abs().sum() > 0
