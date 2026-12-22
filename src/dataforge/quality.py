"""Heuristic quality scoring for text records.

Signals in the spirit of the Gopher/C4 rules: letter and symbol ratios,
repetition, shouting, URL density and Mongolian ad/spam vocabulary. Each failed
check subtracts its weight from 1.0. The report lists every reason so that
thresholds can be tuned on real data instead of trusted blindly.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

SPAM_TERMS = frozenset({
    "залгаарай", "инбокс", "inbox", "хямдрал", "хямдралтай", "урамшуулал",
    "үнэгүй", "хүргэлттэй", "захиалаарай", "лайк", "шэйр", "share", "казино",
    "бооцоо", "ялалт", "шагналт", "дугаараар",
})

# A line reads as prose when it ends like a sentence or holds a full sentence
# inside it ("... юм. 1998 онд ..."): news paragraphs often lose their final
# full stop when scraped, and short abbreviations like "Ж." do not count.
_PROSE_LINE_RE = re.compile(r"[.!?…»\"”)]$|\w{2,}[.!?…][»\"”)]?\s")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WORD_RE = re.compile(r"[^\W_]+")
_ALLOWED_PUNCT = set(".,!?;:-—–()[]\"'«»„“”…%/№")


@dataclass
class QualityConfig:
    min_score: float = 0.5  # used by the pipeline filter
    min_alpha_ratio: float = 0.6
    max_digit_ratio: float = 0.3
    max_symbol_ratio: float = 0.15
    max_upper_ratio: float = 0.6
    max_char_run: int = 12
    max_dup_line_ratio: float = 0.3
    max_short_line_chars: float = 0.5  # share of text in lines of <= 3 words (menus, link lists)
    min_lines_for_menu_check: int = 6
    # Text in sentence-like lines (>= prose_min_words words, ending in . ! ? … » " ”
    # or ")", or holding a full sentence inside). Below min_prose_chars the
    # record is headlines, stubs or lists.
    min_prose_chars: int = 100
    prose_min_words: int = 5
    max_word_repeat_ratio: float = 0.7
    max_urls_per_100_words: float = 5.0
    min_mean_word_len: float = 2.0
    max_mean_word_len: float = 15.0
    spam_terms_threshold: int = 2


WEIGHTS = {
    "low_alpha_ratio": 0.35,
    "high_digit_ratio": 0.25,
    "high_symbol_ratio": 0.3,
    "shouting": 0.2,
    "char_run": 0.3,
    "dup_lines": 0.3,
    "menu_like": 0.4,
    "little_prose": 0.6,
    "word_repetition": 0.4,
    "url_density": 0.3,
    "odd_word_length": 0.25,
    "spam_terms": 0.25,
    "encoding_damage": 0.4,
}


@dataclass
class QualityReport:
    score: float
    issues: list[str] = field(default_factory=list)
    signals: dict[str, float] = field(default_factory=dict)


def _longest_char_run(text: str) -> int:
    best = run = 0
    prev = ""
    for ch in text:
        if ch == prev and not ch.isspace():
            run += 1
        else:
            run = 1
            prev = ch
        best = max(best, run)
    return best


def evaluate(text: str, config: QualityConfig | None = None) -> QualityReport:
    cfg = config or QualityConfig()
    non_space = [ch for ch in text if not ch.isspace()]
    n = len(non_space) or 1
    letters = [ch for ch in non_space if ch.isalpha()]
    n_letters = len(letters) or 1
    digits = sum(ch.isdigit() for ch in non_space)
    symbols = sum(1 for ch in non_space if not ch.isalnum() and ch not in _ALLOWED_PUNCT)
    upper = sum(ch.isupper() for ch in letters)

    words = _WORD_RE.findall(text.casefold())
    n_words = len(words)
    mean_wlen = sum(map(len, words)) / n_words if n_words else 0.0

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    dup_line_ratio = 0.0
    if len(lines) >= 3:
        counts = Counter(lines)
        dup_line_ratio = sum(c - 1 for c in counts.values() if c > 1) / len(lines)

    # Navigation menus and link lists: most of the text sits in runs of 3+
    # consecutive very short lines. Headings separated by blank lines (as in
    # Wikipedia stubs) do not form runs and are not counted.
    short_line_chars = 0.0
    if len(lines) >= cfg.min_lines_for_menu_check:
        in_runs = 0
        run: list[str] = []
        for ln in text.split("\n") + [""]:
            ln = ln.strip()
            if ln and len(ln.split()) <= 3:
                run.append(ln)
                continue
            if len(run) >= 3:
                in_runs += sum(map(len, run))
            run = []
        short_line_chars = in_runs / sum(map(len, lines))

    word_repeat = 0.0
    if n_words >= 20:
        word_repeat = 1 - len(set(words)) / n_words

    prose_chars = sum(
        len(ln) for ln in lines if len(ln.split()) >= cfg.prose_min_words and _PROSE_LINE_RE.search(ln)
    )

    urls = len(_URL_RE.findall(text))
    url_density = urls * 100 / max(n_words, 1)
    spam_hits = len(SPAM_TERMS.intersection(words))

    signals = {
        "alpha_ratio": len(letters) / n,
        "digit_ratio": digits / n,
        "symbol_ratio": symbols / n,
        "upper_ratio": upper / n_letters,
        "char_run": float(_longest_char_run(text)),
        "dup_line_ratio": dup_line_ratio,
        "short_line_chars": short_line_chars,
        "word_repeat_ratio": word_repeat,
        "urls_per_100_words": url_density,
        "mean_word_len": mean_wlen,
        "spam_terms": float(spam_hits),
        "prose_chars": float(prose_chars),
        "replacement_chars": float(text.count("\ufffd")),
    }

    issues = []
    if signals["alpha_ratio"] < cfg.min_alpha_ratio:
        issues.append("low_alpha_ratio")
    if signals["digit_ratio"] > cfg.max_digit_ratio:
        issues.append("high_digit_ratio")
    if signals["symbol_ratio"] > cfg.max_symbol_ratio:
        issues.append("high_symbol_ratio")
    if len(letters) >= 20 and signals["upper_ratio"] > cfg.max_upper_ratio:
        issues.append("shouting")
    if signals["char_run"] > cfg.max_char_run:
        issues.append("char_run")
    if dup_line_ratio > cfg.max_dup_line_ratio:
        issues.append("dup_lines")
    if short_line_chars > cfg.max_short_line_chars:
        issues.append("menu_like")
    if word_repeat > cfg.max_word_repeat_ratio:
        issues.append("word_repetition")
    if url_density > cfg.max_urls_per_100_words:
        issues.append("url_density")
    if n_words and not (cfg.min_mean_word_len <= mean_wlen <= cfg.max_mean_word_len):
        issues.append("odd_word_length")
    if prose_chars < cfg.min_prose_chars:
        issues.append("little_prose")
    if spam_hits >= cfg.spam_terms_threshold:
        issues.append("spam_terms")
    if signals["replacement_chars"] > 0:
        issues.append("encoding_damage")

    score = max(0.0, 1.0 - sum(WEIGHTS[i] for i in issues))
    return QualityReport(round(score, 4), issues, signals)
