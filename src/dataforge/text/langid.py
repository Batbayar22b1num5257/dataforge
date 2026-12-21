"""Heuristic language identification tuned for Mongolian corpora.

Labels:
  mn       Mongolian, Cyrillic script
  mn_latn  Mongolian written in Latin letters (галиг)
  mn_mong  traditional Mongolian script (U+1800-U+18AF)
  ru, kk, en
  mixed    two scripts each hold a large share of the letters
  unknown  too little evidence

This is a transparent rule-based baseline: script ratios, letters unique to a
language (ө/ү for Mongolian vs Russian; ә ғ қ ң ұ і for Kazakh) and stopword
hits. It does not separate Buryat or Kalmyk from Khalkha Mongolian. A trained
model (e.g. GlotLID) can be plugged in later behind the same ``detect`` API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MN_STOPWORDS = frozenset(
    "ба болон нь юм байна байгаа байсан байх энэ тэр эдгээр тэдгээр гэж гэсэн гэх "
    "бол би чи та бид тэд их нэг хүн юу вэ уу үү бөгөөд мөн ч л дээр дахь тул учир "
    "одоо хэд хэрэг монгол улс үед хийх хийсэн бий болно биш ямар гэвч харин".split()
)
RU_STOPWORDS = frozenset(
    "и в не на что с по как это он она они мы вы я к но за из от о для же бы так "
    "все его был была было то у а при уже или если только".split()
)
KK_STOPWORDS = frozenset("және бұл мен үшін деп бар жоқ осы сол да де".split())
MN_LATN_STOPWORDS = frozenset(
    "bn bna baina bainaa ym yum bol gej ene ter sain uu ve bi chi ta bid neg hun "
    "yu yamar ug gesen tegeed ingeed bolno bish hiih shuu bnu bnuu bas odoo yaj "
    "zaa za mon ch ni gedeg baisan baigaa".split()
)
EN_STOPWORDS = frozenset(
    "the and of to in is you that it for are was on with as this be at have not "
    "or by from we they an will can i".split()
)

_KK_LETTERS = set("әғқңұіӘҒҚҢҰІ")
_MN_LETTERS = set("өүӨҮ")
_WORD_RE = re.compile(r"[^\W\d_]+")
_LATN_MN_PATTERN = re.compile(r"aa|uu|ii|kh|ts|^[bcdfghjklmnpqrstvwxz]{2,3}$")
_EN_PATTERN = re.compile(r"th|ing$|tion$|ly$|wh")
# Weak evidence: Mongolian long vowels and case suffixes vs Russian endings.
_MN_CYR_PATTERN = re.compile(r"аа|ээ|оо|уу|өө|үү|(ийг|ийн|ыг|ын|тай|тэй|той|гүй|аар|ээр|оор)$")
_RU_CYR_PATTERN = re.compile(r"(ого|его|ая|ые|ть|ться|ся|ешь|ют|ует|ость)$|ъ")


@dataclass
class LangResult:
    lang: str
    confidence: float
    scripts: dict[str, float] = field(default_factory=dict)  # share of letters per script
    scores: dict[str, float] = field(default_factory=dict)


def script_shares(text: str) -> tuple[dict[str, float], int]:
    counts = {"cyrillic": 0, "latin": 0, "mongolian": 0, "other": 0}
    for ch in text:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if 0x0400 <= o <= 0x04FF:
            counts["cyrillic"] += 1
        elif o < 0x0250 or 0x1E00 <= o <= 0x1EFF:
            counts["latin"] += 1
        elif 0x1800 <= o <= 0x18AF:
            counts["mongolian"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values())
    if not total:
        return {k: 0.0 for k in counts}, 0
    return {k: v / total for k, v in counts.items()}, total


def _pick(scores: dict[str, float]) -> tuple[str, float]:
    total = sum(scores.values())
    if total <= 0:
        return "unknown", 0.0
    lang = max(scores, key=scores.get)
    return lang, scores[lang] / total


def _score_cyrillic(words: list[str]) -> dict[str, float]:
    s = {"mn": 0.0, "ru": 0.0, "kk": 0.0}
    for w in words:
        lw = w.lower()
        if any(ch in _KK_LETTERS for ch in w):
            s["kk"] += 2
        elif any(ch in _MN_LETTERS for ch in w):
            s["mn"] += 2
        elif _MN_CYR_PATTERN.search(lw):
            s["mn"] += 0.5
        elif _RU_CYR_PATTERN.search(lw):
            s["ru"] += 0.5
        if lw in MN_STOPWORDS:
            s["mn"] += 1
        if lw in RU_STOPWORDS:
            s["ru"] += 1
        if lw in KK_STOPWORDS:
            s["kk"] += 1
    return s


def _score_latin(words: list[str]) -> dict[str, float]:
    s = {"mn_latn": 0.0, "en": 0.0}
    for w in words:
        lw = w.lower()
        if lw in MN_LATN_STOPWORDS:
            s["mn_latn"] += 1
        elif _LATN_MN_PATTERN.search(lw):
            s["mn_latn"] += 0.5
        if lw in EN_STOPWORDS:
            s["en"] += 1
        elif _EN_PATTERN.search(lw):
            s["en"] += 0.5
    return s


_NOISE_RE = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+|[@#]\w+|<[A-Z]+>")
MIXED_MIN_SHARE = 0.2  # minority script share at which a text counts as mixed


def detect(text: str) -> LangResult:
    text = _NOISE_RE.sub(" ", text)  # URLs, e-mails, mentions and PII tokens say nothing about language
    shares, n_letters = script_shares(text)
    if n_letters < 3:
        return LangResult("unknown", 0.0, shares)

    if shares["mongolian"] >= 0.5:
        return LangResult("mn_mong", shares["mongolian"], shares)

    words = _WORD_RE.findall(text)
    cyr_words, lat_words = [], []
    for w in words:
        (cyr_words if any("\u0400" <= ch <= "\u04ff" for ch in w) else lat_words).append(w)

    cyr, lat = shares["cyrillic"], shares["latin"]
    if min(cyr, lat) >= MIXED_MIN_SHARE:
        scores = {**_score_cyrillic(cyr_words), **_score_latin(lat_words)}
        return LangResult("mixed", max(cyr, lat), shares, scores)
    if cyr > lat and cyr >= 0.5:
        scores = _score_cyrillic(cyr_words)
    elif lat >= 0.5:
        scores = _score_latin(lat_words)
    else:
        return LangResult("unknown", 0.0, shares)
    lang, conf = _pick(scores)
    return LangResult(lang, conf, shares, scores)
