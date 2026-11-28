"""Turning text into terms.

Search text: lower-case, split on anything that isn't a letter or digit, drop stop words and single letters,
then Porter-stem. Text messages need more care: in spam the money signs, phone numbers and shortcodes carry
more signal than the words, so `sms_tokens` keeps them as tokens of their own instead of throwing them away.
"""

from __future__ import annotations

import re

from .porter import stem

# A standard English stop list (the 127 NLTK-style function words plus a few corpus-neutral fillers).
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on
once only or other our ours ourselves out over own same she should so some such than that the their theirs them
themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves also may might must shall upon within
without among however thus therefore whether yet
""".split())

_WORD = re.compile(r"[a-z0-9]+")


def terms(text: str, stemmed: bool = True, stop: bool = True) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        if len(w) < 2 or (stop and w in STOPWORDS):
            continue
        out.append(stem(w) if stemmed and not w.isdigit() else w)
    return out


# ---------------------------------------------------------------- text messages

_URL = re.compile(r"(https?://\S+|www\.\S+|\S+\.(?:com|co\.uk|net|org|biz)\b\S*)", re.I)
_PHONE = re.compile(r"\b0\d{9,10}\b|\b\d{11}\b")
_SHORTCODE = re.compile(r"\b\d{5}\b")
_MONEY = re.compile(r"[£$€]\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:p|pence|gbp)\b", re.I)
_SMSWORD = re.compile(r"[a-z]+|\d+|[£$€!?]")


def sms_tokens(text: str) -> list[str]:
    """Tokens for the spam filter. Special patterns become placeholder tokens (in angle brackets) before the
    remaining words are split and stemmed; stop words are kept, since "you" and "your" are strong spam words."""
    out = []
    t = text
    for pat, name in ((_URL, "<url>"), (_MONEY, "<money>"), (_PHONE, "<phone>"), (_SHORTCODE, "<shortcode>")):
        n = len(pat.findall(t))
        out += [name] * n
        t = pat.sub(" ", t)
    caps = sum(1 for w in re.findall(r"[A-Za-z]{3,}", t) if w.isupper())
    out += ["<caps>"] * min(caps, 3)
    for w in _SMSWORD.findall(t.lower()):
        if w.isdigit():
            out.append("<num>")
        elif w in "£$€":
            out.append("<money>")
        elif w in "!?":
            out.append(w)
        else:
            out.append(stem(w))
    return out
