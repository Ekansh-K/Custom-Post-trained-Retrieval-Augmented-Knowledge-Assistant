from posttrain.generate.run import extract_final_answer, _first_answer_line, _text_tokenizer


class _Inner:
    def encode(self, text):
        return [1, 2]


class _Processor:
    tokenizer = _Inner()


def test_text_tokenizer_unwraps_vl_processor():
    inner = _Inner()
    proc = _Processor()
    proc.tokenizer = inner
    assert _text_tokenizer(proc) is inner
    assert _text_tokenizer(inner) is inner


def test_first_answer_line_strips_think():
    text = "<think>\nplan\n</think>\nAda Lovelace"
    assert _first_answer_line(text) == "Ada Lovelace"


def test_extract_final_answer_prefers_hash_answer():
    text = (
        "##Reason: The document ##begin_quote## Ada wrote notes. ##end_quote## "
        "from Ada Lovelace. ##Answer: Ada Lovelace"
    )
    assert extract_final_answer(text) == "Ada Lovelace"


def test_extract_final_answer_falls_back_to_first_line():
    assert extract_final_answer("Ada Lovelace") == "Ada Lovelace"


def test_extract_strips_think_then_answer():
    text = "<think>\nplan\n</think>\n##Reason: x ##Answer: Ada"
    assert extract_final_answer(text) == "Ada"


def test_prompt_opened_thinking_and_tagged_answer():
    assert extract_final_answer("reasoning\n</think>\nAda") == "Ada"
    assert extract_final_answer("<answer>\nAda Lovelace\n</answer>") == "Ada Lovelace"


def test_raw_decoder_preserves_search_before_parser():
    from posttrain.generate.run import _decode_new
    from posttrain.rl.search_format import parse_model_turn

    class Sequences:
        shape = (1, 2)

        def __getitem__(self, index):
            return [0, 1]

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "<search>\nAda Lovelace notes\n</search>"

    text = _decode_new(Tokenizer(), Sequences(), [0], raw=True)[0]
    assert parse_model_turn(text)["query"] == "Ada Lovelace notes"


def test_requested_adapter_failure_never_falls_back_to_base(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest
    from posttrain.generate.run import load_generator

    class FailingLoader:
        @staticmethod
        def from_pretrained(**kwargs):
            raise RuntimeError("requested model or adapter could not load")

    monkeypatch.setitem(sys.modules, 'unsloth', SimpleNamespace(FastLanguageModel=FailingLoader))
    with pytest.raises(RuntimeError, match="could not load"):
        load_generator('unused-base', adapter='requested-adapter')
