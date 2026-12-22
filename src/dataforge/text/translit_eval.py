"""Measuring galig -> Cyrillic transliteration against reference pairs.

A reference set is JSONL with one pair per line::

    {"id": "...", "latin": "sain baina uu", "cyrillic": "сайн байна уу", "style": "real"}

Real pairs (galig written by people, Cyrillic written by hand) are what
matters. Until enough exist, ``synthesize`` makes pairs from real Cyrillic
sentences by romanizing them the way people type. Synthetic galig keeps every
vowel, so it measures how well the rules resolve о/ө, у/ү, ы/ий; it does not
measure dropped vowels ("hergtei"), typos or slang. Report both separately and
never present synthetic scores as real-world accuracy.

Metrics, all compared case-insensitively by default:

* CER: character edit distance / reference characters.
* WER: word edit distance / reference words.
* sentence exact match rate.
* Each wrong word is classed as ``ranking`` (the reference spelling was one of
  the rule candidates; a better lexicon or ranker could fix it) or ``rules``
  (the rules can never produce it).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

from dataforge.text.lexicon import Lexicon
from dataforge.text.translit import candidates, detect_scheme, transliterate

# --- synthetic galig ---------------------------------------------------------

# MNS 5217 romanization (ö/ü written explicitly).
_OFFICIAL = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "ye", "ё": "yo",
    "ж": "j", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "ө": "ö", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ү": "ü", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ъ": "i", "ы": "y", "ь": "i", "э": "e", "ю": "yu", "я": "ya",
}

# Chat spelling: letter -> [(latin, weight), ...]. One variant is chosen per
# letter per sentence, because a writer is consistent within one message.
_CHAT: dict[str, list[tuple[str, float]]] = {
    **{k: [(v, 1.0)] for k, v in _OFFICIAL.items()},
    "ө": [("o", 0.5), ("u", 0.5)],
    "ү": [("u", 0.75), ("y", 0.25)],
    "у": [("u", 0.85), ("y", 0.15)],
    "х": [("h", 0.85), ("kh", 0.1), ("x", 0.05)],
    "ц": [("ts", 0.7), ("c", 0.3)],
    "ж": [("j", 0.9), ("zh", 0.1)],
    "ы": [("ii", 0.8), ("i", 0.2)],
    "ь": [("i", 0.6), ("", 0.4)],
    "ъ": [("", 0.6), ("i", 0.4)],
    "щ": [("sh", 1.0)],
}

STYLES = ("chat", "official")


def _pick(options: list[tuple[str, float]], rng: random.Random) -> str:
    r = rng.random() * sum(w for _, w in options)
    for latin, w in options:
        r -= w
        if r <= 0:
            return latin
    return options[-1][0]


def romanize(text: str, style: str = "chat", rng: random.Random | None = None) -> str:
    """Write Cyrillic Mongolian the way it is typed in Latin letters."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    rng = rng or random.Random(0)
    if style == "official":
        table = _OFFICIAL
    else:
        table = {k: _pick(v, rng) for k, v in _CHAT.items()}

    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        low = ch.lower()
        if low == "и" and text[i + 1:i + 2].lower() == "й":
            latin, i = "ii", i + 2  # "ий" is written "ii" in both styles
        elif low in table:
            latin, i = table[low], i + 1
        else:
            out.append(ch)
            i += 1
            continue
        if ch != low and latin:
            # all caps inside an upper-case word ("ХҮН" -> "KHÜN"), else title case
            prev_up = bool(out) and out[-1][-1:].isupper()
            latin = latin.upper() if text[i:i + 1].isupper() or prev_up else latin[0].upper() + latin[1:]
        out.append(latin)
    return "".join(out)


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_WORD_RE = re.compile(r"\w+")
_LATIN_RE = re.compile(r"[A-Za-z]")


def extract_sentences(
    texts: Iterable[str], min_words: int = 4, max_words: int = 25
) -> Iterator[str]:
    """Clean Cyrillic sentences suitable for round-trip tests."""
    for text in texts:
        for line in text.splitlines():
            for sent in _SENT_SPLIT_RE.split(line.strip()):
                sent = sent.strip()
                n = len(_WORD_RE.findall(sent))
                if not (min_words <= n <= max_words) or _LATIN_RE.search(sent):
                    continue
                letters = [c for c in sent if c.isalpha()]
                if letters and all("\u0400" <= c <= "\u04ff" for c in letters):
                    yield sent


def synthesize(
    texts: Iterable[str],
    n: int,
    styles: Iterable[str] = STYLES,
    seed: int = 7,
    min_words: int = 4,
    max_words: int = 25,
) -> list[dict[str, str]]:
    """Reservoir-sample ``n`` sentences and romanize each in every style."""
    rng = random.Random(seed)
    sample: list[str] = []
    seen = 0
    for sent in extract_sentences(texts, min_words, max_words):
        seen += 1
        if len(sample) < n:
            sample.append(sent)
        else:
            j = rng.randrange(seen)
            if j < n:
                sample[j] = sent
    pairs = []
    for k, sent in enumerate(sample):
        for style in styles:
            latin = romanize(sent, style, random.Random(f"{seed}:{k}:{style}"))
            pairs.append({"id": f"syn{k:05d}-{style}", "latin": latin, "cyrillic": sent, "style": style})
    return pairs


# --- metrics -----------------------------------------------------------------

def levenshtein(a, b) -> int:
    """Edit distance between two sequences (strings or word lists)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _norm(text: str, case_sensitive: bool) -> str:
    text = unicodedata.normalize("NFC", text)
    return text if case_sensitive else text.casefold()


def load_pairs(path: str | Path) -> list[dict[str, str]]:
    pairs = []
    with open(path, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: not JSON ({e})") from None
            if not obj.get("skip") and (
                not isinstance(obj.get("latin"), str) or not isinstance(obj.get("cyrillic"), str)
            ):
                raise ValueError(f"{path}:{lineno}: needs string fields 'latin' and 'cyrillic'")
            if obj.get("skip"):
                continue  # the writer marked it as not Mongolian / unclear
            obj.setdefault("id", str(lineno))
            obj.setdefault("style", "real")
            pairs.append(obj)
    return pairs


class _Tally:
    def __init__(self) -> None:
        self.sentences = self.exact = 0
        self.char_edits = self.chars = 0
        self.word_edits = self.words = 0
        self.wrong_words = Counter()  # (latin, ref, hyp) -> count
        self.error_kind = Counter()
        self.char_confusions = Counter()

    def report(self, top: int) -> dict[str, Any]:
        def rate(x, n):
            return round(x / n, 4) if n else None

        return {
            "sentences": self.sentences,
            "words": self.words,
            "cer": rate(self.char_edits, self.chars),
            "wer": rate(self.word_edits, self.words),
            "sentence_exact": rate(self.exact, self.sentences),
            "word_errors_by_kind": dict(self.error_kind),
            "top_char_confusions": [
                {"ref": r, "hyp": h, "count": c} for (r, h), c in self.char_confusions.most_common(top)
            ],
            "top_wrong_words": [
                {"latin": lat, "ref": r, "hyp": h, "count": c}
                for (lat, r, h), c in self.wrong_words.most_common(top)
            ],
        }


def evaluate(
    pairs: list[dict[str, str]],
    lexicon: Lexicon | None = None,
    case_sensitive: bool = False,
    top: int = 25,
) -> dict[str, Any]:
    """Transliterate every pair's ``latin`` and compare with its ``cyrillic``."""
    tallies: dict[str, _Tally] = {"all": _Tally()}
    worst: list[tuple[float, dict]] = []
    for pair in pairs:
        latin = pair["latin"]
        scheme = detect_scheme(latin)
        hyp = _norm(transliterate(latin, lexicon=lexicon).text, case_sensitive)
        ref = _norm(pair["cyrillic"], case_sensitive)
        ref_w, hyp_w = _WORD_RE.findall(ref), _WORD_RE.findall(hyp)
        lat_w = _WORD_RE.findall(latin.casefold())
        c_ed, w_ed = levenshtein(ref, hyp), levenshtein(ref_w, hyp_w)

        groups = [tallies["all"], tallies.setdefault(f"style:{pair.get('style', 'real')}", _Tally())]
        for t in groups:
            t.sentences += 1
            t.exact += ref == hyp
            t.char_edits += c_ed
            t.chars += len(ref)
            t.word_edits += w_ed
            t.words += len(ref_w)

        if w_ed and len(ref_w) == len(hyp_w) == len(lat_w):
            for lw, rw, hw in zip(lat_w, ref_w, hyp_w):
                if rw == hw:
                    continue
                cands = candidates(lw, scheme)
                kind = "unknown" if cands is None else ("ranking" if rw in cands else "rules")
                for t in groups:
                    t.error_kind[kind] += 1
                    t.wrong_words[(lw, rw, hw)] += 1
                    if len(rw) == len(hw):
                        for a, b in zip(rw, hw):
                            if a != b:
                                t.char_confusions[(a, b)] += 1
        elif w_ed:
            for t in groups:
                t.error_kind["unaligned"] += w_ed

        if c_ed:
            worst.append((c_ed / max(len(ref), 1), {"id": pair["id"], "latin": latin, "ref": ref, "hyp": hyp}))

    worst.sort(key=lambda x: -x[0])
    return {
        "lexicon_words": len(lexicon) if lexicon else 0,
        "case_sensitive": case_sensitive,
        "groups": {name: t.report(top) for name, t in tallies.items()},
        "worst_sentences": [dict(item, cer=round(c, 3)) for c, item in worst[:top]],
    }


# --- writing real references --------------------------------------------------

def galig_lines(texts: Iterable[str], min_latin_share: float = 0.6, max_chars: int = 500) -> Iterator[str]:
    """Lines that are mostly Latin letters, deduplicated (case-insensitive)."""
    seen: set[str] = set()
    for text in texts:
        for line in text.splitlines():
            line = " ".join(line.split())
            letters = [c for c in line if c.isalpha()]
            if len(letters) < 3 or len(line) > max_chars:
                continue
            if sum("a" <= c.lower() <= "z" or c in "öüÖÜ" for c in letters) / len(letters) < min_latin_share:
                continue
            key = line.casefold()
            if key not in seen:
                seen.add(key)
                yield line


def make_sheet(
    texts: Iterable[str],
    out_dir: str | Path,
    limit: int | None = None,
    seed: int | None = None,
    source: str = "",
) -> dict[str, Any]:
    """Write items.jsonl, write.html and manifest.json for hand-written references.

    The page shows only the Latin text: pre-filling the tool's own output would
    anchor the writer to it and inflate the score.
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; refusing to overwrite")
    lines = list(galig_lines(texts))
    total = len(lines)
    if seed is not None:
        random.Random(seed).shuffle(lines)
    if limit is not None:
        lines = lines[:limit]
    if not lines:
        raise ValueError("no Latin-script lines found")
    sheet_id = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    items = [{"id": f"g{n + 1:04d}", "latin": line} for n, line in enumerate(lines)]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "items.jsonl", "x", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    template = resources.files("dataforge").joinpath("galig_write.html").read_text(encoding="utf-8")
    payload = json.dumps({"sheet_id": sheet_id, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    with open(out_dir / "write.html", "x", encoding="utf-8", newline="\n") as f:
        f.write(template.replace("/*__DATA__*/null", payload))
    manifest = {
        "sheet_id": sheet_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "candidate_lines": total,
        "items": len(items),
        "seed": seed,
    }
    with open(out_dir / "manifest.json", "x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest
