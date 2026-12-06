from __future__ import annotations

import re

from posttrain.generate.run import extract_final_answer

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
OPEN_RE = re.compile(r"<search>", re.IGNORECASE)


def parse_model_turn(text: str) -> dict:
    text = text or ""
    # A continuation can begin inside a thinking block opened by the prompt.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    m = SEARCH_RE.search(text)
    if m:
        query = " ".join(m.group(1).split())
        if not query or len(SEARCH_RE.findall(text)) != 1 or "<answer>" in text.lower():
            return {"kind": "malformed", "query": None, "answer": None}
        return {"kind": "search", "query": query, "answer": None}
    if OPEN_RE.search(text) or "</search>" in text.lower():
        return {"kind": "malformed", "query": None, "answer": None}
    if "<answer>" in text.lower() and "</answer>" not in text.lower():
        return {"kind": "malformed", "query": None, "answer": None}
    return {"kind": "answer", "query": None, "answer": extract_final_answer(text)}
