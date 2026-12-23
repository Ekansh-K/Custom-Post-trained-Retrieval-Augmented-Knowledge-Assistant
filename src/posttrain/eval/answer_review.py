"""Development-only answer candidates derived from the passages in a saved response."""
import re


def _biographical_name(answer, passages):
    """Expand only explicit aliases or abbreviations in a matching biography."""
    docs = [p for p in passages if p["title"] == answer]
    if len(docs) != 1:
        return None
    text = docs[0]["text"]
    lead = re.match(r"([^(){}:,;\n]{3,70}) \((?:\s*;\s*)?(?:born\b|[^()]{0,30}\d{4}\s*[–-])", text)
    if not lead:
        return None
    name = lead[1]
    if name == answer or len(name.split()) < 2 or not all(w[0].isupper() for w in name.split()):
        return None
    alias = re.search(r"\b(?:stage name|known (?:professionally )?as) " + re.escape(answer) + r"(?!\w)",
                      text.partition(")")[2][:120])
    short, full = answer.split(), name.split()
    initials = (len(short) == len(full) and len(short) >= 2 and short[-1] == full[-1]
                and all(a == b or (a == b[0] + "." and len(b) > 1) for a, b in zip(short, full)))
    if alias or initials:
        return name, [answer]


def _linked_credit(question, passages):
    """Look for one credit on a work explicitly named by a passage about the subject."""
    verbs = r"directed|written|published|produced|composed|created|founded"
    match = re.search(rf"\b({verbs}) by whom?\s*\?$", question, re.I)
    if not match:
        return None
    relation = re.compile(rf"(?i:\b{match[1]} by) ([A-Z][\w'-]+(?: [A-Z][\w'-]+){{1,4}})"
                          r"(?= and (?:starring|featuring)\b|[.,;])")
    candidates = {}
    for anchor in passages:
        subject = anchor["text"].split(",", 1)[0].split(" (", 1)[0]
        if not any(len(n.split()) >= 2 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", question)
                   for n in (anchor["title"], subject)):
            continue
        for work in passages:
            title = work["title"].split(" (", 1)[0]
            if work == anchor or f'"{title}"' not in anchor["text"]:
                continue
            for credit in relation.finditer(work["text"][:500]):
                candidates[credit[1]] = [anchor["title"], work["title"]]
    if len(candidates) == 1:
        return next(iter(candidates.items()))


def propose(question, answer, passages):
    """Return a candidate and the titles used, or preserve the model answer."""
    if not answer.strip():
        return None
    credit = _linked_credit(question, passages)
    if credit:
        if credit[0] == answer:
            return None
        return {"kind": "linked_credit", "answer": credit[0], "sources": credit[1]}
    if answer.casefold() in question.casefold() or re.search(r"\b(?:alias|stage name|nickname)\b", question, re.I):
        return None
    name = _biographical_name(answer, passages)
    if name:
        return {"kind": "name_expansion", "answer": name[0], "sources": name[1]}
    return None
