"""Normalization for Mongolian (Cyrillic) text.

Every step is optional and reports what it changed, so a pipeline run can be
audited. The order of steps is fixed:

1. HTML/markup removal, then MediaWiki table lines
2. Encoding repair (UTF-8 read as CP1252/Latin-1, CP1251 read as CP1252)
3. Unicode normalization (NFC by default)
4. Invisible, control and exotic whitespace characters
5. Mongolian letter substitutes (e.g. fita "ѳ" used instead of "ө")
6. Latin/Cyrillic homoglyphs inside a single word ("Mонгол" -> "Монгол")
7. Whitespace collapsing
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class NormalizeConfig:
    strip_html: bool = True
    strip_wiki_tables: bool = True
    fix_encoding: bool = True
    unicode_form: str = "NFC"  # NFC | NFKC | none
    remove_invisible: bool = True
    fix_mongolian_chars: bool = True
    fix_homoglyphs: bool = True
    collapse_whitespace: bool = True

    def __post_init__(self) -> None:
        if self.unicode_form not in ("NFC", "NFKC", "none"):
            raise ValueError(f"unicode_form must be NFC, NFKC or none, got {self.unicode_form!r}")


@dataclass
class NormalizeResult:
    text: str
    changes: Counter = field(default_factory=Counter)  # step -> number of substitutions
    flags: list[str] = field(default_factory=list)  # problems that could not be fixed


# --- 1. HTML -----------------------------------------------------------------

_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_BLOCK_TAG_RE = re.compile(r"<\s*/?\s*(br|p|div|li|h[1-6]|tr|table|ul|ol|section|article)\b[^>]*>", re.I)
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(\s[^<>]*)?/?>")
_ENTITY_RE = re.compile(r"&(#\d+|#x[0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]{1,31});")


def strip_html(text: str) -> tuple[str, int]:
    n = 0
    text, k = _SCRIPT_STYLE_RE.subn(" ", text)
    n += k
    text, k = _COMMENT_RE.subn(" ", text)
    n += k
    text, k = _BLOCK_TAG_RE.subn("\n", text)
    n += k
    text, k = _TAG_RE.subn("", text)
    n += k
    k = len(_ENTITY_RE.findall(text))
    if k:
        text = html.unescape(text)
        n += k
    return text, n


# MediaWiki table syntax left in extracted article text: "{|", "|-", "|}",
# "| cell || cell", "! header !! header". Whole lines are dropped.
_WIKI_TABLE_LINE_RE = re.compile(r"^[ \t]*(?:\{\||\|\}|\|-|\|\||\||!).*(?:\n|$)", re.M)


def strip_wiki_tables(text: str) -> tuple[str, int]:
    return _WIKI_TABLE_LINE_RE.subn("", text)


# --- 2. Encoding repair ------------------------------------------------------

# Characters CP1252 maps bytes 0x80-0x9F to.
_CP1252_HIGH = "€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ"
# UTF-8 Cyrillic (U+0400-U+04FF) starts with byte D0-D3, which CP1252 shows as Ð Ñ Ò Ó.
_MOJIBAKE_PAIR = "[ÐÑÒÓ][\u0080-\u00bf" + _CP1252_HIGH + "]"
_MOJIBAKE_PAIR_RE = re.compile(_MOJIBAKE_PAIR)
_MOJIBAKE_RUN_RE = re.compile(f"(?:{_MOJIBAKE_PAIR})+")
_LATIN1_LETTER_RE = re.compile("[À-ÿ]")


def _to_cp1252_bytes(s: str) -> bytes:
    out = bytearray()
    for ch in s:
        try:
            out += ch.encode("cp1252")
        except UnicodeEncodeError:
            if ord(ch) < 256:  # bytes CP1252 leaves undefined pass through as Latin-1
                out.append(ord(ch))
            else:
                raise
    return bytes(out)


def _fix_utf8_run(match: re.Match) -> str:
    run = match.group(0)
    try:
        return _to_cp1252_bytes(run).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return run


def _cyrillic_count(text: str) -> int:
    return sum(1 for ch in text if "\u0400" <= ch <= "\u04ff")


def fix_encoding(text: str) -> tuple[str, int, list[str]]:
    """Repair common mojibake. Returns (text, chars_fixed, flags)."""
    flags: list[str] = []
    fixed_count = 0

    if len(_MOJIBAKE_PAIR_RE.findall(text)) >= 2:
        new = _MOJIBAKE_RUN_RE.sub(_fix_utf8_run, text)
        if new != text and _cyrillic_count(new) > _cyrillic_count(text):
            fixed_count += len(text) - len(new)
            text = new
        if _MOJIBAKE_PAIR_RE.search(text):
            flags.append("mojibake_unfixed")

    # Russian-era CP1251 text decoded as CP1252: "Ìîíãîë" -> "Монгол".
    # CP1251 has no Ө/Ү, so Mongolian text in it was already lossy at the source.
    if _cyrillic_count(text) == 0:
        letters = sum(1 for ch in text if ch.isalpha())
        latin1 = len(_LATIN1_LETTER_RE.findall(text))
        if letters >= 4 and latin1 / letters >= 0.5:
            try:
                new = text.encode("cp1252").decode("cp1251")
                if _cyrillic_count(new) >= latin1 * 0.8:
                    fixed_count += latin1
                    text = new
                    flags.append("cp1251_source")
            except (UnicodeEncodeError, UnicodeDecodeError):
                flags.append("mojibake_unfixed")

    if "\ufffd" in text:
        flags.append("replacement_char")
    return text, fixed_count, flags


# --- 4. Invisible / control / whitespace characters --------------------------

# ZWJ/ZWNJ (U+200C/D) are kept: emoji sequences and traditional Mongolian
# script shaping depend on them.
_INVISIBLE_RE = re.compile("[\u200b\u2060\ufeff\u00ad\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_EXOTIC_SPACE_RE = re.compile("[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
_CONTROL_RE = re.compile("[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")


def clean_invisible(text: str) -> tuple[str, int]:
    n = 0
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text, k = _INVISIBLE_RE.subn("", text)
    n += k
    text, k = _EXOTIC_SPACE_RE.subn(" ", text)
    n += k
    text, k = _CONTROL_RE.subn("", text)
    n += k
    return text, n


# --- 5. Mongolian letter substitutes -----------------------------------------

# Letters typed in place of Ө/ө and Ү/ү when a keyboard or font lacked them.
# Kazakh "Ұ/ұ" is deliberately not mapped: it is a real letter in Kazakh text.
MONGOLIAN_CHAR_FIXES = {
    "\u0472": "Ө", "\u0473": "ө",  # Ѳ ѳ  Cyrillic fita
    "\u04e6": "Ө", "\u04e7": "ө",  # Ӧ ӧ  O with diaeresis
    "\u019f": "Ө", "\u0275": "ө",  # Ɵ ɵ  Latin barred o
    "\u04f0": "Ү", "\u04f1": "ү",  # Ӱ ӱ  U with diaeresis
}
_MN_FIX_TABLE = str.maketrans(MONGOLIAN_CHAR_FIXES)
_MN_FIX_RE = re.compile("[" + "".join(MONGOLIAN_CHAR_FIXES) + "]")


def fix_mongolian_chars(text: str) -> tuple[str, int]:
    n = len(_MN_FIX_RE.findall(text))
    return (text.translate(_MN_FIX_TABLE), n) if n else (text, 0)


# --- 6. Homoglyphs -----------------------------------------------------------

LATIN_TO_CYRILLIC = {
    "A": "А", "a": "а", "B": "В", "C": "С", "c": "с", "E": "Е", "e": "е",
    "H": "Н", "K": "К", "k": "к", "M": "М", "O": "О", "o": "о", "P": "Р",
    "p": "р", "T": "Т", "X": "Х", "x": "х", "y": "у", "Y": "Ү",
}
CYRILLIC_TO_LATIN = {v: k for k, v in LATIN_TO_CYRILLIC.items()}
_WORD_RE = re.compile(r"[^\W\d_]+")


def _is_cyr(ch: str) -> bool:
    return "\u0400" <= ch <= "\u04ff"


def _is_ascii_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def fix_homoglyphs(text: str) -> tuple[str, int]:
    """Fix words that mix Latin and Cyrillic look-alike letters.

    The script with more letters in the word wins; a word is changed only when
    every minority letter has a look-alike in the majority script.
    """
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        word = m.group(0)
        cyr = sum(1 for ch in word if _is_cyr(ch))
        lat = sum(1 for ch in word if _is_ascii_letter(ch))
        if not cyr or not lat:
            return word
        if cyr >= lat:
            minority, table = [ch for ch in word if _is_ascii_letter(ch)], LATIN_TO_CYRILLIC
        else:
            minority, table = [ch for ch in word if _is_cyr(ch)], CYRILLIC_TO_LATIN
        if not all(ch in table for ch in minority):
            return word
        count += len(minority)
        return "".join(table.get(ch, ch) if (ch in minority) else ch for ch in word)

    return _WORD_RE.sub(repl, text), count


# --- 7. Whitespace -----------------------------------------------------------

_SPACES_RE = re.compile(r"[ \t]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")


def collapse_whitespace(text: str) -> str:
    text = _SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NEWLINES_RE.sub("\n\n", text).strip()


# --- Entry point -------------------------------------------------------------


def normalize(text: str, config: NormalizeConfig | None = None) -> NormalizeResult:
    cfg = config or NormalizeConfig()
    res = NormalizeResult(text=text)
    t = text

    if cfg.strip_html and ("<" in t or "&" in t):
        t, n = strip_html(t)
        if n:
            res.changes["html"] += n
    if cfg.strip_wiki_tables and ("|" in t or "!" in t):
        t, n = strip_wiki_tables(t)
        if n:
            res.changes["wiki_tables"] += n
    if cfg.fix_encoding:
        t, n, flags = fix_encoding(t)
        if n:
            res.changes["encoding"] += n
        res.flags.extend(flags)
    if cfg.unicode_form != "none":
        new = unicodedata.normalize(cfg.unicode_form, t)
        if new != t:
            res.changes["unicode"] += 1
            t = new
    if cfg.remove_invisible:
        t, n = clean_invisible(t)
        if n:
            res.changes["invisible"] += n
    if cfg.fix_mongolian_chars:
        t, n = fix_mongolian_chars(t)
        if n:
            res.changes["mongolian_chars"] += n
    if cfg.fix_homoglyphs:
        t, n = fix_homoglyphs(t)
        if n:
            res.changes["homoglyphs"] += n
    if cfg.collapse_whitespace:
        t = collapse_whitespace(t)

    res.text = t
    return res
