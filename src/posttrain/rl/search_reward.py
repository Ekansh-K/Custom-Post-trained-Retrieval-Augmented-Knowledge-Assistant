from posttrain.eval.metrics import exact_match
from posttrain.generate.run import extract_final_answer

FORMAT_PENALTY = 0.2


def search_reward(final_answer: str, gold: str, malformed: bool, *, format_penalty: float = FORMAT_PENALTY) -> float:
    r = float(exact_match(extract_final_answer(final_answer or ""), gold))
    if malformed:
        r -= format_penalty
    return r
