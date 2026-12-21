"""Detection and masking of personal data common in Mongolian text.

Covers e-mail addresses, Mongolian civil registration numbers (two Cyrillic
letters + 8 digits, e.g. "УБ99112233") and Mongolian phone numbers (8 digits
starting with 6-9, optional +976). This supports compliance with Mongolia's
2021 Law on Personal Data Protection; it is pattern matching, not a guarantee:
names and addresses are not detected yet.
"""

from __future__ import annotations

import re
from collections import Counter

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
REGNUM_RE = re.compile(r"(?<!\w)[А-ЯЁӨҮа-яёөү]{2}\d{8}(?!\d)")
# Not preceded by a letter, digit, "+" or "-" and not followed by "-digit":
# digits inside ISBN 0-8047-1160-7 or hex 0x80000000 are not phones.
PHONE_RE = re.compile(r"(?<![\w+-])(?:\+?976[\s-]?)?[6-9]\d{3}[\s-]?\d{4}(?!-?\d)")

_PATTERNS = (("email", EMAIL_RE, "<EMAIL>"), ("regnum", REGNUM_RE, "<REGNUM>"), ("phone", PHONE_RE, "<PHONE>"))

MODES = ("mask", "flag", "off")


def scrub(text: str, mode: str = "mask") -> tuple[str, Counter]:
    """Return (text, counts). ``mask`` replaces matches, ``flag`` only counts."""
    if mode not in MODES:
        raise ValueError(f"pii mode must be one of {MODES}, got {mode!r}")
    counts: Counter = Counter()
    if mode == "off":
        return text, counts
    # Patterns run in order on the masked text, so a phone pattern cannot also
    # match the digits of a registration number. "flag" discards the result.
    masked = text
    for name, pattern, token in _PATTERNS:
        masked, n = pattern.subn(token, masked)
        if n:
            counts[name] += n
    return (masked if mode == "mask" else text), counts
