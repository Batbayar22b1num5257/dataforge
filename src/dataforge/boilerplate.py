"""Removal of lines that repeat across many documents (menus, footers, tags).

Web pages from one site share navigation ("Нүүр хуудас", "Холбоо барих"),
copyright footers and "related news" headline lists; Wikipedia dumps carry
category tags ("1950 онд төрсөн"). Each of these lines appears in many
documents, while real prose almost never does. So the pipeline makes a first
pass over the input to count, for every distinct line, the number of documents
it occurs in, and drops lines that reach ``min_docs``.

Lines are compared after casefolding, collapsing whitespace and replacing
digit runs with 0, so "3 өдрийн өмнө" and "12 өдрийн өмнө" are one line.

A short repeated line directly followed by a prose sentence is kept, unless
it comes right after another repeated line: that is a section heading
("Намтар", "Эдийн засаг") introducing real text, not the end of a menu.

Memory: one 8-byte key per distinct line plus a dict entry (~100 bytes), so
about 1 GB per 10 million distinct lines.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

_DIGITS_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")
_SENTENCE_END_RE = re.compile(r"[.!?…»\"”)]\s*$")


@dataclass
class BoilerplateConfig:
    enabled: bool = True
    min_docs: int = 10  # a line found in this many documents is boilerplate
    keep_headings: bool = True  # keep a short repeated line that is followed by prose
    heading_max_words: int = 6  # longer repeated lines (notices, headlines) are never headings
    prose_min_words: int = 5  # prose: this many words and ends like a sentence


def line_key(line: str) -> int | None:
    norm = _WS_RE.sub(" ", _DIGITS_RE.sub("0", line.casefold())).strip()
    if not norm:
        return None
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "little")


class LineCounter:
    """Counts in how many documents each distinct line occurs."""

    def __init__(self) -> None:
        self.doc_freq: Counter = Counter()
        self.docs = 0

    def add(self, text: str) -> None:
        self.docs += 1
        keys = {line_key(line) for line in text.split("\n")}
        keys.discard(None)
        self.doc_freq.update(keys)

    def repeated(self, min_docs: int) -> frozenset[int]:
        return frozenset(k for k, c in self.doc_freq.items() if c >= min_docs)


def strip(text: str, repeated: frozenset[int], config: BoilerplateConfig) -> tuple[str, int]:
    """Drop repeated lines from ``text``; returns (text, lines removed)."""
    if not repeated:
        return text, 0
    lines = text.split("\n")
    keys = [line_key(line) for line in lines]
    is_rep = [k is not None and k in repeated for k in keys]
    if not any(is_rep):
        return text, 0

    def prose_follows(i: int) -> bool:
        for j in range(i + 1, len(lines)):
            if keys[j] is None:
                continue  # skip blank lines
            nxt = lines[j]
            return (not is_rep[j] and len(nxt.split()) >= config.prose_min_words
                    and bool(_SENTENCE_END_RE.search(nxt)))
        return False

    out: list[str] = []
    removed = 0
    for i, line in enumerate(lines):
        # A heading stands alone and introduces prose; a line right after
        # another repeated line is part of a menu run.
        heading = (
            config.keep_headings
            and is_rep[i]
            and len(line.split()) <= config.heading_max_words
            and not (i > 0 and is_rep[i - 1])
            and prose_follows(i)
        )
        if is_rep[i] and not heading:
            removed += 1
            continue
        out.append(line)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return cleaned, removed
