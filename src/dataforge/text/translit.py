"""Latin-script Mongolian ("галиг") to Cyrillic transliteration.

Two input conventions are handled:

* ``official``: MNS 5217-style romanization, which writes ö/ü explicitly
  ("Ulaanbaatar", "ööriin"). Here "y" means "ы" and o/u are unambiguous.
* ``chat``: everyday social-media spelling without ö/ü ("sain baina uu",
  "hergtei"). Here o can be о/ө and u/y can be у/ү.

For chat text the module uses vowel harmony: an ambiguous o/u takes the
harmony class (back: a, front: e) of the nearest vowel that settles it. When a
``Lexicon`` is supplied, every candidate spelling of an ambiguous word is
generated and the most frequent real word wins.

Known limits, stated so nobody mistakes this for a model: chat spelling often
drops vowels ("hergtei" for "хэрэгтэй") and those cannot be restored by rules;
palatalized stems ("сургуулийн") need the lexicon to get "ий" instead of "ы".
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

from dataforge.text.lexicon import Lexicon

_VOWELS = set("aeiouyöü")
_I_DIPHTHONG_BASE = set("aeoöuüy")  # vowels after which "i" becomes "й"
_Y_DIPHTHONG_BASE = set("aeoöuü")  # vowels after which "y" becomes "й"

_CONSONANT_DIGRAPHS = {"sh": "ш", "ch": "ч", "ts": "ц", "kh": "х", "zh": "ж"}
_SINGLE = {
    "a": "а", "b": "б", "c": "ц", "d": "д", "e": "э", "f": "ф", "g": "г",
    "h": "х", "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "p": "п",
    "q": "к", "r": "р", "s": "с", "t": "т", "v": "в", "w": "в", "x": "х",
    "z": "з", "ö": "ө", "ü": "ү",
}
_IOTATED = {"a": "я", "e": "е", "o": "ё", "u": "ю"}
# After these Cyrillic letters back-vowel words still take "ий", not "ы".
_II_AFTER = set("жчшгкйьиаоуэөүеёюя")

# Common non-Mongolian tokens seen in galig chat that must stay as they are.
DEFAULT_KEEP_WORDS = frozenset({
    "ok", "okay", "pls", "plz", "lol", "wifi", "facebook", "fb", "google",
    "youtube", "email", "gmail", "app", "ai", "online", "offline", "ios",
    "android", "iphone", "covid", "vs", "etc", "http", "https", "www",
})

_TOKEN_RE = re.compile(
    r"(?P<protected>https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+|[@#]\w+)"
    r"|(?P<word>[A-Za-zÖÜöü]+)"
)


@dataclass
class TranslitResult:
    text: str
    scheme: str
    words: int = 0
    ambiguous: int = 0
    resolved_by_lexicon: int = 0


def detect_scheme(text: str) -> str:
    return "official" if re.search("[öüÖÜ]", text) else "chat"


def _harmony_marks(word: str) -> list[tuple[int, str]]:
    """Positions of vowels that settle harmony: 'a' -> back, 'e'/'ö'/'ü' -> front."""
    marks = []
    for i, ch in enumerate(word):
        if ch == "a":
            marks.append((i, "back"))
        elif ch in "eöü":
            # "ye" is the letter е; it is still a front vowel.
            marks.append((i, "front"))
    return marks


def _local_harmony(pos: int, marks: list[tuple[int, str]]) -> str | None:
    if not marks:
        return None
    return min(marks, key=lambda m: (abs(m[0] - pos), m[0] > pos))[1]


def _segments(word: str, scheme: str) -> list[tuple[str, ...]]:
    """Split a lowercase Latin word into Cyrillic options; option 0 is the rule default."""
    marks = _harmony_marks(word)
    segs: list[tuple[str, ...]] = []
    n = len(word)
    i = 0

    def prev_latin() -> str:
        return word[i - 1] if i > 0 else ""

    def last_cyr() -> str:
        return segs[-1][0][-1] if segs else ""

    while i < n:
        c = word[i]
        nxt = word[i + 1] if i + 1 < n else ""

        if word.startswith("shch", i):
            segs.append(("щ",))
            i += 4
            continue
        if word[i:i + 2] in _CONSONANT_DIGRAPHS:
            segs.append((_CONSONANT_DIGRAPHS[word[i:i + 2]],))
            i += 2
            continue

        if c == "y":
            if nxt in _IOTATED:
                if nxt == "u" and i + 2 == n and scheme == "chat":
                    # word-final "yu" is how chat writes "юу"/"юү" ("yu ve")
                    h = _local_harmony(i, marks)
                    segs.append(("юү", "юу") if h == "front" else ("юу", "юү"))
                else:
                    segs.append((_IOTATED[nxt],))
                i += 2
                continue
            if prev_latin() in _Y_DIPHTHONG_BASE and (not nxt or nxt not in _VOWELS):
                segs.append(("й",))
            elif scheme == "official":
                segs.append(("ы",))
            else:
                # Chat writers use "y" for both у and ү (they look alike).
                h = _local_harmony(i, marks)
                segs.append(("у", "ү") if h == "back" else ("ү", "у"))
            i += 1
            continue

        if c == "i":
            if nxt == "i":
                h = _local_harmony(i, marks)
                if h == "front" or last_cyr() in _II_AFTER or not segs:
                    segs.append(("ий",))
                elif scheme == "official":
                    segs.append(("ий",))
                else:
                    segs.append(("ы", "ий"))
                i += 2
                continue
            if prev_latin() in _I_DIPHTHONG_BASE and (not nxt or nxt not in _VOWELS):
                segs.append(("й",))
            else:
                segs.append(("и",))
            i += 1
            continue

        if c in "ou":
            if scheme == "official":
                segs.append(("о",) if c == "o" else ("у",))
            else:
                h = _local_harmony(i, marks)
                if c == "o":
                    segs.append(("ө", "о") if h == "front" else ("о", "ө"))
                else:
                    # Chat writes ө as "u" too ("ugluu" = өглөө); the extra option
                    # is only picked when a lexicon confirms it.
                    segs.append(("ү", "ө", "у") if h == "front" else ("у", "ү", "ө"))
            i += 1
            continue

        segs.append((_SINGLE.get(c, c),))
        i += 1
    return segs


def _restore_case(src: str, dst: str) -> str:
    if len(src) > 1 and src.isupper():
        return dst.upper()
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def transliterate_word(
    word: str,
    scheme: str = "chat",
    lexicon: Lexicon | None = None,
    max_candidates: int = 256,
) -> tuple[str, bool, bool]:
    """Return (cyrillic, was_ambiguous, resolved_by_lexicon)."""
    segs = _segments(word.lower(), scheme)
    default = "".join(s[0] for s in segs)
    ambiguous = any(len(s) > 1 for s in segs)
    resolved = False
    if ambiguous and lexicon is not None and len(lexicon):
        combos = 1
        for s in segs:
            combos *= len(s)
        if combos <= max_candidates:
            best, best_f = default, lexicon.freq(default)
            for parts in itertools.product(*segs):
                cand = "".join(parts)
                f = lexicon.freq(cand)
                if f > best_f:
                    best, best_f = cand, f
            if best != default:
                resolved = True
            default = best
    return _restore_case(word, default), ambiguous, resolved


def transliterate(
    text: str,
    scheme: str = "auto",
    lexicon: Lexicon | None = None,
    keep_words: frozenset[str] = DEFAULT_KEEP_WORDS,
) -> TranslitResult:
    """Convert the Latin-script Mongolian words of ``text`` to Cyrillic.

    Cyrillic text, numbers, punctuation, URLs, e-mails, @mentions and #tags are
    left untouched. Short all-caps tokens (acronyms such as "UB", "IT") are kept
    unless the whole text is upper case.
    """
    if scheme == "auto":
        scheme = detect_scheme(text)
    if scheme not in ("chat", "official"):
        raise ValueError(f"scheme must be auto, chat or official, got {scheme!r}")

    letters = [ch for ch in text if ch.isalpha()]
    all_caps_text = bool(letters) and all(ch.isupper() for ch in letters)
    result = TranslitResult(text="", scheme=scheme)

    def repl(m: re.Match) -> str:
        if m.group("protected"):
            return m.group(0)
        word = m.group("word")
        if word.lower() in keep_words:
            return word
        if not all_caps_text and 2 <= len(word) <= 4 and word.isupper():
            return word
        out, amb, res = transliterate_word(word, scheme, lexicon)
        result.words += 1
        result.ambiguous += amb
        result.resolved_by_lexicon += res
        return out

    result.text = _TOKEN_RE.sub(repl, text)
    return result
