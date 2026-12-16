"""Summarize a prior attempt while retaining failing checks and marking shortened text."""
from __future__ import annotations

import re

SUMMARY_LIMIT = 4000          # characters of the "previous attempt" block in a repair prompt
MARKER = "[truncated: {shown} of {total} characters shown]"
SHORT_MARKER = "[truncated]"
_SENTENCE = re.compile(r"(?<=[.!?。；;])\s+|\n+")


def clip(text: str, limit: int) -> str:
    """`text` if it fits in `limit` characters, else a prefix plus the truncation marker (within `limit`)."""
    text = text or ""
    if len(text) <= limit:
        return text
    shown = limit - len(MARKER.format(shown=limit, total=len(text))) - 1
    if shown <= 0:
        return SHORT_MARKER[:max(limit, 0)]
    return text[:shown].rstrip() + " " + MARKER.format(shown=shown, total=len(text))


def _mentions(sentence: str, keys) -> bool:
    lower = sentence.lower()
    return any(k.lower() in lower or k.lower().replace("_", " ") in lower for k in keys)


def focus(text: str, keys, limit: int) -> str:
    """Like `clip`, but keeps the sentences naming one of `keys` first (in their original order)."""
    text = text or ""
    if len(text) <= limit or not keys:
        return clip(text, limit)
    marker_room = len(MARKER.format(shown=len(text), total=len(text))) + 1
    budget = limit - marker_room
    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    order = [i for i, s in enumerate(sentences) if _mentions(s, keys)] + \
            [i for i, s in enumerate(sentences) if not _mentions(s, keys)]
    kept, used = set(), 0
    for i in order:
        cost = len(sentences[i]) + 1
        if used + cost > budget:
            continue
        kept.add(i)
        used += cost
    if not kept:
        return clip(text, limit)
    body = " ".join(sentences[i] for i in sorted(kept))
    return body + " " + MARKER.format(shown=len(body), total=len(text))


def compact(structure, texts, limit: int, *, keys=()) -> str:
    """Preserve structured fields even when they exceed the character limit.

    Share the remaining space among text fields, prioritizing sentences that mention keys.
    """
    lines = [f"{label}: {value}" for label, value in structure]
    texts = [(label, text or "(none)") for label, text in texts]
    room = limit - sum(len(line) + 1 for line in lines) - sum(len(label) + 3 for label, _ in texts)
    shares, pending = {}, sorted(range(len(texts)), key=lambda i: len(texts[i][1]))
    while pending:
        equal = max(room, 0) // len(pending)
        index = pending.pop(0)
        shares[index] = min(len(texts[index][1]), equal)
        room -= shares[index]
    for index, (label, text) in enumerate(texts):
        share = shares[index]
        lines.append(f"{label}: {text if len(text) <= share else focus(text, keys, share)}")
    return "\n".join(lines)


def summarize_previous(failing, observations, prompt, *, feedback="", strategy="", limit=SUMMARY_LIMIT) -> str:
    """The previous attempt as a bounded, structured summary for the repair proposer.

    Failing checks are never dropped; observations come before the change that was made
    for that attempt and the previous prompt, which is context only.
    """
    structure = [("Failing checks", ", ".join(failing) or "(none)")]
    if strategy:
        structure.append(("Previous attempt strategy", strategy))
    texts = [("Reviewer observations", observations),
             ("Change made for the previous attempt", feedback or "(none: initial attempt)"),
             ("Previous generation prompt (context only)", prompt)]
    return compact(structure, texts, limit, keys=failing)
