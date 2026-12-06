"""Search rollouts with an exact token history and a model-action loss mask.

The initial prompt and retrieved observations are conditioning tokens. Every
sampled token, including tool tags and EOS, remains an action in the objective.
No model output is decoded and retokenized to construct its training labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from posttrain.generate.run import _render_prompt, _text_tokenizer
from posttrain.rl.search_format import parse_model_turn


@dataclass
class Trajectory:
    input_ids: list[int]
    action_mask: list[int]
    turns: list[dict] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    retrieved_titles: list[str] = field(default_factory=list)
    final_answer: str = ""
    malformed: bool = False
    stop_reason: str = ""

    def append(self, ids: list[int], *, action: bool) -> None:
        self.input_ids.extend(ids)
        self.action_mask.extend([int(action)] * len(ids))

    def to_dict(self) -> dict:
        return asdict(self)


def group_advantages(rewards: list[float]) -> list[float]:
    if not rewards or not all(math.isfinite(r) for r in rewards):
        raise ValueError("A group requires finite rewards")
    mean = sum(rewards) / len(rewards)
    std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
    return [(r - mean) / (std + 1e-8) for r in rewards]


CONCISE_ANSWER_REQUIREMENT = (
    "Inside <answer>, give only the shortest answer that fully answers the question, "
    "without an explanation or introductory sentence."
)


def search_prompt(question: str, passages: list[dict], *, search: bool = True,
                  concise_answer: bool = False) -> str:
    instruction = (
        "Answer the question using the evidence. You may reason before acting. "
        "To find more evidence, write <search>query</search> and wait for the results. "
        "Finish with <answer>short answer</answer>."
        if search else
        "Answer the question using the evidence. Finish with <answer>short answer</answer>."
    )
    if concise_answer:
        instruction += " " + CONCISE_ANSWER_REQUIREMENT
    return instruction + "\n\n" + observation(passages) + "\nQuestion: " + question


def observation(passages: list[dict]) -> str:
    text = "\n\n".join(f"Title: {p['title']}\n{p['text']}" for p in passages)
    return "<information>\n" + text + "\n</information>\n"


def observation_ids(tokenizer, passages: list[dict], budget: int) -> list[int]:
    opening = tokenizer.encode("<information>\n", add_special_tokens=False)
    closing = tokenizer.encode("\n</information>\n", add_special_tokens=False)
    if budget < len(opening) + len(closing):
        raise ValueError("Observation budget cannot fit its delimiters")
    body = "\n\n".join(f"Title: {p['title']}\n{p['text']}" for p in passages)
    ids = tokenizer.encode(body, add_special_tokens=False)
    return opening + ids[:budget - len(opening) - len(closing)] + closing


def sample_turn(model, tokenizer, history: list[int], max_new_tokens: int, *, sample: bool):
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    class StopAction(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, len(history):], skip_special_tokens=True)
            return torch.tensor(["</search>" in text.lower() or "</answer>" in text.lower()],
                                device=input_ids.device)

    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    config = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=sample, temperature=1.0,
        top_k=0, top_p=1.0, repetition_penalty=1.0,
        eos_token_id=eos, pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id),
        use_cache=True,
    )
    device = next(model.parameters()).device
    ids = torch.tensor([history], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                generation_config=config,
                                stopping_criteria=StoppingCriteriaList([StopAction()]))
    sampled = output[0, len(history):].tolist()
    text = tokenizer.decode(sampled, skip_special_tokens=True)
    eos_ids = eos if isinstance(eos, list) else [eos]
    reason = "tag" if "</search>" in text.lower() or "</answer>" in text.lower() else (
        "eos" if sampled and sampled[-1] in eos_ids else "length")
    return sampled, text, reason


def rollout(model, tokenizer, question: str, passages: list[dict], retrieve, *,
            max_context: int = 2048, max_new_tokens: int = 128,
            max_observation_tokens: int = 384, max_searches: int = 2,
            sample: bool = True, search: bool = True, turn_fn=None, observation_fn=None,
            concise_answer: bool = False) -> Trajectory:
    tok = _text_tokenizer(tokenizer)
    rendered = _render_prompt(tokenizer, tok, search_prompt(question, passages, search=search,
                                                          concise_answer=concise_answer))
    prefix = tok.encode(rendered, add_special_tokens=False)
    if len(prefix) >= max_context:
        raise ValueError("Initial prompt exceeds context budget; prepare a smaller evidence pack")
    trajectory = Trajectory(list(prefix), [0] * len(prefix))
    turn_fn = turn_fn or sample_turn
    for _ in range(max_searches + 1):
        room = max_context - len(trajectory.input_ids)
        if room < 1:
            trajectory.stop_reason = "context_limit"
            return trajectory
        start = len(trajectory.input_ids)
        ids, text, reason = turn_fn(model, tok, trajectory.input_ids,
                                    min(room, max_new_tokens), sample=sample)
        if not ids:
            raise RuntimeError("Generation returned no sampled tokens")
        trajectory.append(ids, action=True)
        parsed = parse_model_turn(text)
        trajectory.turns.append({"start": start, "end": len(trajectory.input_ids),
                                 "text": text, "stop_reason": reason, "kind": parsed["kind"]})
        if reason == "length":
            trajectory.stop_reason = "completion_limit"
            return trajectory
        if parsed["kind"] == "malformed":
            trajectory.malformed = True
            trajectory.stop_reason = "malformed"
            return trajectory
        if parsed["kind"] == "answer":
            trajectory.final_answer = parsed["answer"] or ""
            trajectory.stop_reason = "answer"
            return trajectory
        if not search or len(trajectory.queries) >= max_searches:
            trajectory.stop_reason = "search_limit"
            return trajectory
        trajectory.queries.append(parsed["query"])
        more = retrieve(parsed["query"])
        trajectory.retrieved_titles.extend(p["title"] for p in more)
        obs_ids = (observation_fn or observation_ids)(tok, more, max_observation_tokens)
        if len(trajectory.input_ids) + len(obs_ids) >= max_context:
            trajectory.stop_reason = "context_limit"
            return trajectory
        trajectory.append(obs_ids, action=False)
    raise AssertionError("Unreachable episode state")


def action_logprobs(model, trajectory: Trajectory):
    """Score sampled actions under precisely their rollout conditioning tokens."""
    import torch
    import torch.nn.functional as F

    if len(trajectory.input_ids) != len(trajectory.action_mask) or trajectory.action_mask[0]:
        raise ValueError("Misaligned trajectory mask")
    device = next(model.parameters()).device
    ids = torch.tensor([trajectory.input_ids], dtype=torch.long, device=device)
    mask = torch.tensor(trajectory.action_mask[1:], dtype=torch.bool, device=device)
    if not mask.any():
        raise ValueError("Trajectory has no actions")
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    # Select action positions before materializing float32 vocabulary probabilities.
    logits = logits[0, :-1][mask].float()
    labels = ids[0, 1:][mask]
    return -F.cross_entropy(logits, labels, reduction="none")


def supervised_search_trace(tokenizer, row, passages, retrieve, cfg) -> Trajectory | None:
    """Oracle-title demonstrations, retained only when all supporting facts are visible.

    These are labeled SFT data, never policy rollouts or RL successes.
    """
    from posttrain.eval.metrics import normalize_answer

    prefix = tokenizer.encode(_render_prompt(tokenizer, tokenizer,
        search_prompt(row["question"], passages)), add_special_tokens=False)
    trace = Trajectory(list(prefix), [0] * len(prefix))
    visible_parts = [tokenizer.decode(tokenizer.encode(observation(passages), add_special_tokens=False),
                                     skip_special_tokens=True)]
    present = {p["title"] for p in passages}
    missing = [t for t in dict.fromkeys(row["gold_titles"]) if t not in present]
    for title in missing[:cfg["max_searches"]]:
        text = f"<search>{title}</search>"
        start = len(trace.input_ids)
        trace.append(tokenizer.encode(text, add_special_tokens=False), action=True)
        trace.turns.append({"start": start, "end": len(trace.input_ids), "text": text,
                            "kind": "search", "stop_reason": "supervised"})
        trace.queries.append(title)
        more = retrieve(title)
        observed = observation_ids(tokenizer, more, cfg["max_observation_tokens"])
        trace.append(observed, action=False)
        visible_parts.append(tokenizer.decode(observed, skip_special_tokens=True))
    by_title = {p["title"]: p for p in row.get("paragraphs", [])}
    facts = row.get("supporting_facts", [])
    if not facts:
        return None
    visible = normalize_answer(' '.join(visible_parts))
    for fact in facts:
        sentences = by_title.get(fact["title"], {}).get("sentences", [])
        index = fact["sent_id"]
        if not 0 <= index < len(sentences) or normalize_answer(sentences[index]) not in visible:
            return None
    text = f"<answer>{row['answer']}</answer>"
    start = len(trace.input_ids)
    answer_ids = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        answer_ids.append(tokenizer.eos_token_id)
    trace.append(answer_ids, action=True)
    trace.turns.append({"start": start, "end": len(trace.input_ids), "text": text,
                        "kind": "answer", "stop_reason": "supervised"})
    trace.final_answer = row["answer"]
    trace.stop_reason = "supervised"
    return trace if len(trace.input_ids) <= cfg["max_context"] else None


def clipped_loss(current, old, reference, advantage: float, *, clip: float, beta: float):
    """Token-mean clipped group-relative surrogate, with sampled k3 KL."""
    import torch

    if current.shape != old.shape or current.shape != reference.shape:
        raise ValueError("Policy probabilities must describe the same sampled tokens")
    ratio = (current - old).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    diff = reference - current
    kl = diff.exp() - diff - 1
    loss = (-surrogate + beta * kl).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite policy loss")
    return loss, kl.detach().mean()
