from __future__ import annotations


def format_rag_prompt(question: str, passages: list[dict]) -> str:
    """Numbered title+text passages, short-answer instruction."""
    lines = [
        "Use only the passages. Answer with a short phrase.",
        "",
        "Passages:",
    ]
    for i, passage in enumerate(passages, start=1):
        title = passage.get("title") or ""
        text = passage.get("text") or ""
        lines.append(f"[{i}] Title: {title}")
        lines.append(text)
        lines.append("")
    lines.append(f"Question: {question}")
    lines.append("Answer:")
    return "\n".join(lines)


def format_closed_book_prompt(question: str) -> str:
    return (
        "Answer with a short phrase. Do not invent citations.\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def format_raft_prompt(question: str, passages: list[dict]) -> str:
    lines = [
        "Use the passages. Quote evidence with ##begin_quote## and ##end_quote##.",
        "Ignore passages that do not help. End with ##Answer: and a short phrase.",
        "",
        "Passages:",
    ]
    for i, passage in enumerate(passages, start=1):
        title = passage.get("title") or ""
        text = passage.get("text") or ""
        lines.append(f"[{i}] Title: {title}")
        lines.append(text)
        lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)
