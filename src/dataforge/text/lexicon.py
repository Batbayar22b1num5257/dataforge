"""Word-frequency lexicon built from Cyrillic Mongolian text.

Used to choose between transliteration candidates ("ugui" -> "угуй" or "үгүй").
Stored as UTF-8 TSV: ``word<TAB>count``, most frequent first.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

_CYR_WORD_RE = re.compile(r"[\u0400-\u04ff]+")


def cyrillic_words(text: str) -> list[str]:
    return [w.casefold() for w in _CYR_WORD_RE.findall(text)]


class Lexicon:
    def __init__(self, counts: dict[str, int] | None = None):
        self.counts: dict[str, int] = dict(counts or {})

    def __len__(self) -> int:
        return len(self.counts)

    def __contains__(self, word: str) -> bool:
        return word.casefold() in self.counts

    def freq(self, word: str) -> int:
        return self.counts.get(word.casefold(), 0)

    @classmethod
    def build(cls, texts: Iterable[str], min_count: int = 1) -> "Lexicon":
        counter: Counter = Counter()
        for text in texts:
            counter.update(cyrillic_words(text))
        return cls({w: c for w, c in counter.items() if c >= min_count})

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for word, count in sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0])):
                f.write(f"{word}\t{count}\n")

    @classmethod
    def load(cls, path: str | Path) -> "Lexicon":
        counts: dict[str, int] = {}
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line:
                    continue
                word, sep, count = line.partition("\t")
                if not sep or not count.isdigit():
                    raise ValueError(f"{path}:{lineno}: expected 'word<TAB>count', got {line!r}")
                counts[word.casefold()] = counts.get(word.casefold(), 0) + int(count)
        return cls(counts)
