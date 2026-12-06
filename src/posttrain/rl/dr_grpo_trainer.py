"""Dr. GRPO / DAPO multi-turn search RL objective and composite verifiable reward.

Designed for native-BF16 high-VRAM GPUs (Colab A100 40/80GB or L40S 48GB) on Qwen3.5-9B:
- Unbiased Dr. GRPO fixed-length normalization (no per-trajectory length-bias distortion).
- DAPO-style asymmetric clipping (clip_low=0.2, clip_high=0.28) and zero-variance group skipping.
- Composite verifiable reward combining strict EM, token F1, malformed/timeout penalties, and
  duplicate-query penalties (preventing search-budget loops while preserving short-answer accuracy).
- Strict retrieved-token masking (prompts, observations, and notices excluded from loss).
"""
from __future__ import annotations

import math

from posttrain.eval.metrics import exact_match, normalize_answer, token_f1
from posttrain.rl.trajectory import Trajectory


ABSTENTION_STRINGS = frozenset({
    "",
    "none",
    "unknown",
    "n a",
    "na",
    "not mentioned",
    "not mentioned in provided text",
    "not provided",
    "not specified",
    "not stated",
    "cannot be determined",
    "no information",
})


def composite_search_reward(
    trajectory: Trajectory,
    gold_answer: str,
    *,
    em_weight: float = 0.5,
    f1_weight: float = 0.5,
    malformed_penalty: float = 0.25,
    search_limit_penalty: float = 0.20,
    duplicate_query_penalty: float = 0.05,
    abstention_penalty: float = 0.15,
) -> dict:
    """Verifiable outcome + process-hygiene reward for multi-turn search trajectories."""
    pred = trajectory.final_answer or ""
    em = float(exact_match(pred, gold_answer))
    f1 = float(token_f1(pred, gold_answer))
    base_score = em_weight * em + f1_weight * f1

    penalty = 0.0
    abstained = False
    if trajectory.malformed or trajectory.stop_reason in ("malformed", "completion_limit", "context_limit"):
        penalty += malformed_penalty
    elif trajectory.stop_reason == "search_limit":
        penalty += search_limit_penalty
    elif em == 0.0 and normalize_answer(pred) in ABSTENTION_STRINGS:
        abstained = True
        penalty += abstention_penalty

    norm_queries = [normalize_answer(q) for q in trajectory.queries]
    dup_count = len(norm_queries) - len(set(norm_queries))
    if dup_count > 0:
        penalty += duplicate_query_penalty * dup_count

    total = base_score - penalty
    return {
        "reward": float(total),
        "em": em,
        "f1": f1,
        "base_score": base_score,
        "penalty": penalty,
        "abstained": abstained,
        "duplicate_queries": dup_count,
    }


def dr_grpo_advantages(rewards: list[float], *, std_normalize: bool = False) -> list[float] | None:
    """Compute Dr. GRPO group-relative advantages; returns None for zero-variance groups (DAPO dynamic filter).

    By default uses mean-centering only (Dr. GRPO removes std division to eliminate difficulty-level
    weighting bias). Set `std_normalize=True` for standard GRPO z-scoring.
    """
    if not rewards or not all(math.isfinite(r) for r in rewards):
        raise ValueError("Group requires finite rewards")
    mean = sum(rewards) / len(rewards)
    diffs = [r - mean for r in rewards]
    var = sum(d * d for d in diffs) / len(diffs)
    if var < 1e-12:
        return None
    if std_normalize:
        std = math.sqrt(var)
        return [d / (std + 1e-8) for d in diffs]
    return diffs


def dr_grpo_clipped_loss(
    current_logp,
    old_logp,
    ref_logp,
    advantage: float,
    *,
    length_norm: float = 256.0,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    beta: float = 0.01,
):
    """Dr. GRPO fixed-length normalized, asymmetrically clipped surrogate loss with k3 KL.

    Dividing by fixed `length_norm` instead of per-sequence `len(current_logp)` avoids the standard
    GRPO length bias that rewards overly verbose wrong traces and underweights concise search actions.
    """
    import torch

    if current_logp.shape != old_logp.shape or current_logp.shape != ref_logp.shape:
        raise ValueError("Log-probability tensors must have identical shapes")
    if current_logp.numel() == 0:
        raise ValueError("Cannot compute loss on empty action sequence")
    ratio = (current_logp - old_logp).exp()
    clipped = ratio.clamp(1.0 - clip_low, 1.0 + clip_high)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    diff = ref_logp - current_logp
    kl = diff.exp() - diff - 1.0
    loss = (-surrogate + beta * kl).sum() / float(length_norm)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite Dr. GRPO loss")
    return loss, kl.detach().mean()
