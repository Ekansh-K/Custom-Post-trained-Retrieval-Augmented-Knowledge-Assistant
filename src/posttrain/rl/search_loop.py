from __future__ import annotations

from posttrain.generate.prompts import format_rag_prompt
from posttrain.rl.search_format import parse_model_turn


def search_user_prompt(question: str, passages: list[dict]) -> str:
    base = format_rag_prompt(question, passages)
    extra = (
        "If the passages are not enough, output <search>your query</search> "
        "and nothing else. Otherwise answer with a short phrase."
    )
    return extra + "\n\n" + base


def _pack_more(passages: list[dict]) -> str:
    lines = ["Additional passages:"]
    for i, p in enumerate(passages, start=1):
        lines.append(f"[{i}] Title: {p.get('title') or ''}")
        lines.append(p.get("text") or "")
        lines.append("")
    return "\n".join(lines)


def run_search_episode(
    generate_fn,
    retrieve_fn,
    question,
    first_passages,
    max_extra_hops=2,
    max_new_tokens=64,
):
    prompt = search_user_prompt(question, first_passages)
    hops = 0
    queries = []
    texts = []
    malformed = False
    final = ""
    last_prompt = prompt
    while True:
        last_prompt = prompt
        text = generate_fn(prompt)
        texts.append(text)
        parsed = parse_model_turn(text)
        if parsed["kind"] == "answer":
            final = parsed["answer"] or ""
            break
        if parsed["kind"] == "malformed":
            malformed = True
            final = ""
            break
        if hops >= max_extra_hops:
            final = ""
            break
        hops += 1
        queries.append(parsed["query"])
        more = retrieve_fn(parsed["query"])
        prompt = (
            prompt
            + "\n"
            + text
            + "\n"
            + _pack_more(more)
            + f"Question: {question}\nAnswer:"
        )
    return {
        "final_answer": final,
        "hops": hops,
        "queries": queries,
        "malformed": malformed,
        "texts": texts,
        "last_prompt": last_prompt,
    }
