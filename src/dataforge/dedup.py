"""Exact deduplication on a canonical form of the text.

Two records are duplicates when they are equal after case folding, removing
punctuation/symbols and collapsing whitespace. Keys are 16-byte BLAKE2b digests
kept in memory (roughly 100 bytes per unique record in CPython), which is fine
up to tens of millions of records; a disk-backed index is the next step.
Near-duplicate (MinHash) detection is planned for phase 4.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

_PUNCT_RE = re.compile(r"[^\w\s]|_")
_WS_RE = re.compile(r"\s+")


def canonical(text: str, ignore_case: bool = True, ignore_punct: bool = True) -> str:
    t = unicodedata.normalize("NFKC", text)
    if ignore_case:
        t = t.casefold()
    if ignore_punct:
        t = _PUNCT_RE.sub(" ", t)
    return _WS_RE.sub(" ", t).strip()


class ExactDeduplicator:
    def __init__(self, ignore_case: bool = True, ignore_punct: bool = True):
        self.ignore_case = ignore_case
        self.ignore_punct = ignore_punct
        self._seen: set[bytes] = set()

    def __len__(self) -> int:
        return len(self._seen)

    def key(self, text: str) -> bytes:
        c = canonical(text, self.ignore_case, self.ignore_punct)
        return hashlib.blake2b(c.encode("utf-8"), digest_size=16).digest()

    def is_duplicate(self, text: str) -> bool:
        """True if seen before; otherwise remembers the text and returns False."""
        k = self.key(text)
        if k in self._seen:
            return True
        self._seen.add(k)
        return False
