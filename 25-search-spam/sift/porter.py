"""The Porter stemmer (M. F. Porter, "An algorithm for suffix stripping", Program 14(3), 1980).

This follows Porter's own reference implementation rather than the paper word for word, because the official
test vocabulary (tartarus.org/martin/PorterStemmer, voc.txt → output.txt, checked in tests) was produced by it.
It differs from the paper in two places: step 2 maps "-bli" to "-ble" (the paper has "-abli" to "-able") and adds
"-logi" to "-log".

Words are split into consonant runs C and vowel runs V, so every word has the form [C](VC)^m[V]; m is the
"measure". A rule (m > k) S1 → S2 replaces suffix S1 by S2 only when the stem left over has measure above k.
"""

from __future__ import annotations

from functools import lru_cache


def _cons(w: str, i: int) -> bool:
    """Is w[i] a consonant? y counts as a consonant at the start or after a vowel, a vowel after a consonant."""
    c = w[i]
    if c in "aeiou":
        return False
    if c == "y":
        return i == 0 or not _cons(w, i - 1)
    return True


def _measure(stem: str) -> int:
    """Number of VC sequences in stem."""
    m, i, n = 0, 0, len(stem)
    while i < n and _cons(stem, i):
        i += 1
    while i < n:
        while i < n and not _cons(stem, i):
            i += 1
        if i >= n:
            break
        while i < n and _cons(stem, i):
            i += 1
        m += 1
    return m


def _has_vowel(stem: str) -> bool:
    return any(not _cons(stem, i) for i in range(len(stem)))


def _double_cons(w: str) -> bool:
    return len(w) >= 2 and w[-1] == w[-2] and _cons(w, len(w) - 1)


def _cvc(w: str) -> bool:
    """Ends consonant-vowel-consonant, the last not w, x or y (as in hop, but not snow, box, tray)."""
    n = len(w)
    if n < 3 or not _cons(w, n - 1) or _cons(w, n - 2) or not _cons(w, n - 3):
        return False
    return w[-1] not in "wxy"


def _replace(w: str, rules, min_m: int) -> str:
    """Apply the first rule whose suffix matches (only that one is tried, matched or not)."""
    for suffix, repl in rules:
        if w.endswith(suffix):
            stem = w[: len(w) - len(suffix)]
            return stem + repl if _measure(stem) > min_m else w
    return w


STEP2 = [
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"), ("bli", "ble"),
    ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
    ("iviti", "ive"), ("biliti", "ble"), ("logi", "log"),
]
STEP3 = [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"), ("ful", ""), ("ness", "")]
STEP4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion", "ou", "ism", "ate",
         "iti", "ous", "ive", "ize"]


def _step2(w: str) -> str:
    # Porter's code switches on the penultimate letter and tries a fixed list of suffixes; taking the longest
    # matching suffix gives the same answers (all 23,531 words of the test vocabulary agree).
    best = None
    for suffix, repl in STEP2:
        if w.endswith(suffix) and (best is None or len(suffix) > len(best[0])):
            best = (suffix, repl)
    if best is None:
        return w
    stem = w[: len(w) - len(best[0])]
    return stem + best[1] if _measure(stem) > 0 else w


def _step3(w: str) -> str:
    best = None
    for suffix, repl in STEP3:
        if w.endswith(suffix) and (best is None or len(suffix) > len(best[0])):
            best = (suffix, repl)
    if best is None:
        return w
    stem = w[: len(w) - len(best[0])]
    return stem + best[1] if _measure(stem) > 0 else w


def _step4(w: str) -> str:
    best = None
    for suffix in STEP4:
        if w.endswith(suffix) and (best is None or len(suffix) > len(best)):
            best = suffix
    if best is None:
        return w
    stem = w[: len(w) - len(best)]
    if _measure(stem) <= 1:
        return w
    if best == "ion" and not (stem and stem[-1] in "st"):
        return w
    return stem


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    w = word.lower()
    if len(w) <= 2:
        return w
    # Step 1a: plurals.
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # Step 1b: -ed and -ing.
    fix = False
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    elif w.endswith("ed") and _has_vowel(w[:-2]):
        w, fix = w[:-2], True
    elif w.endswith("ing") and _has_vowel(w[:-3]):
        w, fix = w[:-3], True
    if fix:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _double_cons(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _measure(w) == 1 and _cvc(w):
            w += "e"
    # Step 1c: y → i after a vowel somewhere in the stem.
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"
    w = _step2(w)
    w = _step3(w)
    w = _step4(w)
    # Step 5a: final e.
    if w.endswith("e"):
        m = _measure(w[:-1])
        if m > 1 or (m == 1 and not _cvc(w[:-1])):
            w = w[:-1]
    # Step 5b: -ll → -l when m > 1.
    if _measure(w) > 1 and _double_cons(w) and w.endswith("l"):
        w = w[:-1]
    return w
