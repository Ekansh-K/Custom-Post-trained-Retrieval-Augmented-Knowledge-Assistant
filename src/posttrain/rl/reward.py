from __future__ import annotations

from posttrain.eval.metrics import exact_match
from posttrain.generate.run import extract_final_answer


def completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "")
        return str(last)
    return str(completion or "")


def em_reward(completions, answer, **kwargs) -> list[float]:
    golds = answer
    if isinstance(golds, str):
        golds = [golds] * len(completions)
    out = []
    for comp, gold in zip(completions, golds):
        pred = extract_final_answer(completion_text(comp))
        out.append(float(exact_match(pred, gold)))
    return out


def group_has_variance(rewards: list[float]) -> bool:
    if not rewards:
        return False
    return max(rewards) - min(rewards) > 1e-9
