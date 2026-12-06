"""Small LoRA mechanics checks for the text-only Qwen3.5 training path."""
from __future__ import annotations

import hashlib
import json

import torch
import torch.nn.functional as F


LORA_TARGETS = [
    "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
    "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj",
]


def base_hash(model):
    """Use the frozen reference hash convention, ignoring inserted LoRA tensors."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    digest = hashlib.sha256()
    for name, parameter in base.named_parameters():
        if ".lora_" in name:
            continue
        name = name.replace(".base_layer.", ".")
        digest.update(json.dumps([name, list(parameter.shape), str(parameter.dtype)]).encode())
        flat = parameter.detach().reshape(-1)
        for start in range(0, parameter.numel(), 4_194_304):
            digest.update(flat[start:start + 4_194_304].cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def attach_adapter(model, rank=8):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=2 * rank, target_modules=LORA_TARGETS,
        lora_dropout=0., bias="none", task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if ".lora_" not in name:
                raise ValueError("Unexpected trainable base weight: " + name)
            parameter.data = parameter.data.float()
    return model


def action_positions(trace):
    ids, mask = trace["input_ids"], trace["action_mask"]
    if len(ids) != len(mask) or not mask or mask[0] or set(mask) - {0, 1}:
        raise ValueError("Invalid action mask")
    positions = [i - 1 for i, action in enumerate(mask) if action]
    if not positions:
        raise ValueError("No action targets")
    return positions


def selected_action_scores(model, trace):
    """Project only action-predicting states through the vocabulary head.

    Causal positions are one before the action tokens. Conditioning tokens still
    participate in the forward/backward computation but are never targets.
    """
    positions = action_positions(trace)
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([trace["input_ids"]], dtype=torch.long, device=device)
    # Accelerate moves tensor kwargs to the dispatch root, which need not be
    # the final hidden-state device. Python indices stay device-independent.
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                   logits_to_keep=positions).logits[0].float()
    targets = ids[0, torch.tensor(positions, device=device) + 1].to(logits.device)
    return -F.cross_entropy(logits, targets, reduction="none"), logits.argmax(-1)


def memory_trace(trace, total_tokens):
    """Prepend public conditioning for a synthetic length stress test only."""
    positions = action_positions(trace)
    extra = total_tokens - len(trace["input_ids"])
    if extra < 0:
        raise ValueError("Stress profile would truncate a real trace")
    prefix = trace["input_ids"][:positions[0] + 1]
    if not prefix:
        raise ValueError("No public conditioning prefix")
    padding = (prefix * ((extra + len(prefix) - 1) // len(prefix)))[:extra]
    return {"input_ids": padding + trace["input_ids"],
            "action_mask": [0] * extra + trace["action_mask"],
            "synthetic_memory_only": True, "extra_conditioning_tokens": extra}


def gradient_report(model):
    result = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            if not parameter.requires_grad or ".lora_" not in name:
                raise ValueError("Base weight received a gradient")
            gradient = parameter.grad.detach()
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite adapter gradient: " + name)
            result.append({"name": name, "device": str(parameter.device),
                           "norm": float(gradient.float().norm()), "numel": parameter.numel()})
    if not result or not any(r["norm"] > 0 for r in result):
        raise ValueError("No nonzero adapter gradient")
    return result


def action_backward(model, trace, optimizer, scaler, *, max_retries=7, min_scale=1.,
                    on_overflow=None, check_budget=None):
    """Retry the same action loss after AMP overflow without dropping an update.

    Return finite, unscaled gradients for the caller to clip and step. Failed
    attempts use GradScaler's checked skip, then repeat the identical trace and
    RNG state at a smaller scale. Persistent overflow remains a terminal error.
    """
    if max_retries < 0 or min_scale <= 0:
        raise ValueError("Invalid AMP retry bounds")
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    attempts = []
    for attempt in range(max_retries + 1):
        if check_budget is not None:
            check_budget()
        optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        with torch.autocast('cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):
            values, _ = selected_action_scores(model, trace)
            loss = -values.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SFT loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        try:
            report = gradient_report(model)
        except FloatingPointError as error:
            scale = scaler.get_scale()
            invalid = [name for name, p in model.named_parameters()
                       if p.grad is not None and not torch.isfinite(p.grad).all()]
            retry = scaler.is_enabled() and attempt < max_retries and scale / 2 >= min_scale
            event = {"attempt": attempt + 1, "scale": scale, "loss": float(loss.detach()),
                     "nonfinite_tensors": invalid, "will_retry": retry}
            attempts.append(event)
            if on_overflow is not None:
                on_overflow(event)
            if not retry:
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("AMP overflow retry bound exhausted") from error
            # unscale_ recorded the nonfinite gradients, so step skips Adam.
            # update then clears the scaler's per-optimizer state for a retry.
            scaler.step(optimizer)
            scaler.update()
            if not scaler.get_scale() < scale:
                raise FloatingPointError("AMP did not reduce the overflowing scale")
            del values, loss
            continue
        return values, loss, report, attempts
    raise AssertionError("Unreachable AMP retry state")


def memory_report():
    return [{"device": i, "name": torch.cuda.get_device_name(i),
             "allocated": torch.cuda.memory_allocated(i), "reserved": torch.cuda.memory_reserved(i),
             "peak_allocated": torch.cuda.max_memory_allocated(i),
             "peak_reserved": torch.cuda.max_memory_reserved(i),
             "total": torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())]
