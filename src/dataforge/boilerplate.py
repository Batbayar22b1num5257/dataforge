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

Memory: 8 bytes per line occurrence (lines are deduplicated per document),
so ~0.8 GB per 100 million lines, plus a sort of the same size at the end.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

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
    keep_first_min_words: int = 8  # longer repeated lines stay in their first document (0: drop all)


def line_key(line: str) -> int | None:
    norm = _WS_RE.sub(" ", _DIGITS_RE.sub("0", line.casefold())).strip()
    if not norm:
        return None
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "little")


class LineCounter:
    """Counts in how many documents each distinct line occurs, and the first
    document (by ordinal) it occurs in.

    Keys are kept as uint64 arrays with a uint32 document ordinal (12 bytes
    per line occurrence, deduplicated per document) and counted with one sort
    at the end, instead of ~100 bytes per distinct line in a dict.
    """

    _FLUSH = 1 << 20

    def __init__(self) -> None:
        self.docs = 0
        self.distinct: int | None = None  # known after repeated()
        self._keys: list[np.ndarray] = []
        self._ords: list[np.ndarray] = []
        self._buf_k: list[int] = []
        self._buf_o: list[int] = []

    def add(self, text: str, ordinal: int | None = None) -> None:
        """Add one document; ``ordinal`` is its position in the input."""
        ordinal = self.docs if ordinal is None else ordinal
        self.docs += 1
        keys = {line_key(line) for line in text.split("\n")}
        keys.discard(None)
        self._buf_k.extend(keys)
        self._buf_o.extend([ordinal] * len(keys))
        if len(self._buf_k) >= self._FLUSH:
            self._flush()

    def add_keys(self, keys: np.ndarray, ordinals: np.ndarray, docs: int) -> None:
        """Merge keys computed elsewhere (e.g. by a worker), in input order."""
        self.docs += docs
        if len(keys):
            self._keys.append(np.asarray(keys, dtype=np.uint64))
            self._ords.append(np.asarray(ordinals, dtype=np.uint32))

    def _flush(self) -> None:
        if self._buf_k:
            self._keys.append(np.fromiter(self._buf_k, dtype=np.uint64, count=len(self._buf_k)))
            self._ords.append(np.fromiter(self._buf_o, dtype=np.uint32, count=len(self._buf_o)))
            self._buf_k, self._buf_o = [], []

    def repeated(self, min_docs: int) -> dict[int, int]:
        """Lines in at least ``min_docs`` documents -> ordinal of the first one."""
        self._flush()
        if not self._keys:
            self.distinct = 0
            return {}
        keys = np.concatenate(self._keys)
        ords = np.concatenate(self._ords)
        uniq, first, counts = np.unique(keys, return_index=True, return_counts=True)
        self.distinct = len(uniq)
        sel = counts >= min_docs
        return dict(zip(uniq[sel].tolist(), ords[first[sel]].tolist()))


def doc_keys(docs: list[tuple[int, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Per-document distinct line keys of (ordinal, text) pairs, concatenated,
    with the ordinal of each key's document."""
    keys_out: list[int] = []
    ords_out: list[int] = []
    for ordinal, text in docs:
        keys = {line_key(line) for line in text.split("\n")}
        keys.discard(None)
        keys_out.extend(keys)
        ords_out.extend([ordinal] * len(keys))
    return (np.fromiter(keys_out, dtype=np.uint64, count=len(keys_out)),
            np.fromiter(ords_out, dtype=np.uint32, count=len(ords_out)))


def strip(
    text: str,
    repeated: dict[int, int],
    config: BoilerplateConfig,
    ordinal: int | None = None,
) -> tuple[str, int]:
    """Drop repeated lines from ``text`` (document number ``ordinal``).

    A long line (``keep_first_min_words`` words or more) is copied content
    rather than navigation: it stays in the first document that has it and
    is dropped from later copies, so an article reposted on ten sites keeps
    one copy instead of vanishing from all of them.
    """
    if not repeated:
        return text, 0
    lines = text.split("\n")
    keys = [line_key(line) for line in lines]
    long_min = config.keep_first_min_words

    def repeated_here(k: int | None, line: str) -> bool:
        if k is None or k not in repeated:
            return False
        if long_min and ordinal is not None and len(line.split()) >= long_min:
            return repeated[k] != ordinal  # the first copy is kept
        return True

    is_rep = [repeated_here(k, line) for k, line in zip(keys, lines)]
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
