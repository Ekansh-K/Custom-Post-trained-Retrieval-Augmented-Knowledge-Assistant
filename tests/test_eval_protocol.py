from pathlib import Path

from posttrain.eval.protocol import MAX_NEW_TOKENS, PROMPT_STYLE, warn_if_unfair


def test_locked_eval_is_rag_256():
    assert MAX_NEW_TOKENS == 256
    assert PROMPT_STYLE == "rag"
    assert warn_if_unfair(256, "rag") is None
    assert warn_if_unfair(64, "rag") is not None
    assert warn_if_unfair(256, "raft") is not None


def test_stage_wrappers_use_locked_decode():
    s4 = Path("scripts/eval_s4.py").read_text(encoding="utf-8")
    s3 = Path("scripts/eval_s3.py").read_text(encoding="utf-8")
    assert "str(MAX_NEW_TOKENS)" in s4
    assert "str(MAX_NEW_TOKENS)" in s3
    assert "PROMPT_STYLE" in s3
    assert '"512"' not in s3.split("Published", 1)[0]
