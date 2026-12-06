from __future__ import annotations

from typing import Any

def _text_tokenizer(tokenizer: Any) -> Any:
    """Qwen3.5 Unsloth returns a VL processor; encode text with the inner tokenizer."""
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and callable(getattr(inner, "encode", None)):
        return inner
    return tokenizer


def _model_device(model: Any):
    try:
        device = getattr(model, "device", None)
        if device is not None:
            return device
    except Exception:
        pass
    return next(model.parameters()).device


def load_generator(model_id: str, max_seq_length: int = 4096, adapter: str | None = None):
    """Load 4-bit QLoRA student. Unsloth if present, else bitsandbytes."""
    try:
        from unsloth import FastLanguageModel

        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=max_seq_length,
                load_in_4bit=True,
                offload_embedding=False,
            )
        except TypeError:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=max_seq_length,
                load_in_4bit=True,
            )
        try:
            emb = model.get_input_embeddings()
            import torch

            if next(emb.parameters()).device.type != "cuda" and torch.cuda.is_available():
                emb.to("cuda")
                print("moved input embeddings back to cuda", flush=True)
        except Exception:
            pass
        if adapter:
            from peft import PeftModel

            if not isinstance(model, PeftModel):
                model = PeftModel.from_pretrained(model, adapter)
            else:
                model.load_adapter(adapter, adapter_name="sft")
                model.set_adapter("sft")
            print(f"loaded adapter {adapter}", flush=True)
        FastLanguageModel.for_inference(model)
        return model, tokenizer
    except Exception:
        if adapter:
            raise  # A requested adapter must never silently become a base-model evaluation.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
        return model, tokenizer


def generate_answer(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 256,
) -> str:
    return generate_n_answers(
        model, tokenizer, prompt, n=1, temperature=0.0, max_new_tokens=max_new_tokens
    )[0]


def _render_prompt(tokenizer: Any, tok: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    templater = tokenizer if hasattr(tokenizer, "apply_chat_template") else tok
    try:
        return templater.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return templater.apply_chat_template(messages, **kwargs)


def _decode_new(tok: Any, sequences, prompt_lens: list[int], *, raw: bool = False) -> list[str]:
    answers = []
    for i in range(sequences.shape[0]):
        start = prompt_lens[i] if i < len(prompt_lens) else prompt_lens[-1]
        decoded = tok.decode(sequences[i][start:], skip_special_tokens=True).strip()
        answers.append(decoded if raw else extract_final_answer(decoded))
    return answers


def generate_n_answers(
    model: Any,
    tokenizer: Any,
    prompt: str,
    n: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 256,
    *,
    raw: bool = False,
) -> list[str]:
    packed = generate_n_answers_batch(
        model, tokenizer, [prompt], n=n, temperature=temperature, max_new_tokens=max_new_tokens,
        raw=raw,
    )
    return packed[0] if packed else []


def generate_n_answers_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    n: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 256,
    *,
    raw: bool = False,
) -> list[list[str]]:
    """One generate call for many prompts. Greedy if temperature<=0. Sample n each otherwise."""
    import torch

    if not prompts or n < 1:
        return [[] for _ in prompts]
    tok = _text_tokenizer(tokenizer)
    texts = [_render_prompt(tokenizer, tok, p) for p in prompts]
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
        if pad_id is not None and getattr(tok, "pad_token", None) is None:
            tok.pad_token = tok.eos_token
    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    encoded = tok(texts, return_tensors="pt", padding=True)
    tok.padding_side = old_side
    device = _model_device(model)
    inputs = {
        k: v.to(device)
        for k, v in encoded.items()
        if k in ("input_ids", "attention_mask")
    }
    prompt_len = inputs["input_ids"].shape[-1]
    lens = [prompt_len] * (len(prompts) * (n if temperature > 0 else 1))
    gen_kw: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if pad_id is not None:
        gen_kw["pad_token_id"] = pad_id
    sample = temperature > 0
    if sample:
        gen_kw.update(do_sample=True, temperature=float(temperature), num_return_sequences=int(n))
    else:
        gen_kw["do_sample"] = False
        n = 1
    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kw)
    if out.dim() == 1:
        out = out.unsqueeze(0)
    flat = _decode_new(tok, out, lens, raw=raw)
    grouped: list[list[str]] = []
    for i in range(len(prompts)):
        grouped.append(flat[i * n : (i + 1) * n])
    return grouped


def extract_final_answer(text: str) -> str:
    import re

    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1].strip()
    tagged = re.search(r"<answer>(.*?)</answer>", cleaned, re.DOTALL | re.IGNORECASE)
    if tagged:
        return " ".join(tagged.group(1).split())
    lower = cleaned.lower()
    for marker in ("##answer:", "answer:"):
        idx = lower.rfind(marker)
        if idx != -1:
            tail = cleaned[idx + len(marker) :].strip()
            line = tail.splitlines()[0].strip() if tail else ""
            if line:
                return line
    return _first_answer_line(cleaned)


def _first_answer_line(text: str) -> str:
    cleaned = text.strip()
    if "<think>" in cleaned:
        end = cleaned.find("</think>")
        if end != -1:
            cleaned = cleaned[end + len("</think>") :].strip()
    for line in cleaned.splitlines():
        line = line.strip()
        if line:
            return line
    return cleaned
