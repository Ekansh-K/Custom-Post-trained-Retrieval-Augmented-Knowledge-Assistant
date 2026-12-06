"""Locked generator eval. Sampling/Pass@K may use a shorter budget.

Historical S4/S5 numbers used max_new_tokens 64. Do not compare those
EM scores to S0/S1 (256) as if they were the same decode.
"""

MAX_NEW_TOKENS = 256
PROMPT_STYLE = "rag"
RETRIEVERS = "hybrid,closed_book"


def warn_if_unfair(max_new_tokens: int, prompt_style: str) -> str | None:
    if max_new_tokens == MAX_NEW_TOKENS and prompt_style == PROMPT_STYLE:
        return None
    return (
        f"unfair-eval: max_new_tokens={max_new_tokens} prompt_style={prompt_style}; "
        f"locked protocol is {MAX_NEW_TOKENS} / {PROMPT_STYLE}"
    )
