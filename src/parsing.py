"""Semantic polyp-size bin extraction and dataset label normalization."""

import re
from typing import Optional

PROMPT_PREFIX = "<VQA> "
BINS = ["<5", "5-10", "11-20", ">20"]
BIN2IDX = {b: i for i, b in enumerate(BINS)}
ALL_5CLS = ["<5", "5-10", "11-20", ">20", "none"]

_SEP = re.compile(r"\s*;\s*")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_UNIT = r"(?:mm|millimet(?:er|re)s?)"
_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
}


def _canon(a: str) -> str:
    return re.sub(r"mm\b", "", str(a).strip().lower()).strip()


def sort_key(a: str) -> Optional[float]:
    m = _NUM.search(str(a))
    if not m:
        return None
    v = float(m.group())
    return v - 0.5 if str(a).startswith("<") else v


def size_label(raw: Optional[str]) -> Optional[str]:
    """Select canonical largest-polyp (max policy) bin from semicolon-delimited annotations."""
    if raw is None:
        return None
    atoms = [_canon(a) for a in _SEP.split(str(raw)) if a.strip()]
    sized = [a for a in atoms if sort_key(a) is not None]
    return max(sized, key=sort_key) if sized else None


def _norm_words(t: str) -> str:
    t = re.sub(r"(\d)\s*-\s*(?=(?:to|and|mm|millimet))", r"\1 ", t)
    for w, v in _WORDS.items():
        t = re.sub(rf"\b{w}\b(?=\s+{_UNIT})", str(v), t)
        t = re.sub(rf"\b{w}\b(?=\s+(?:to|and|through)\s+\w+\s+{_UNIT})", str(v), t)
    return t


_EDGES = {b: sort_key(b) for b in BINS}
_LOWEST, _HIGHEST = BINS[0], BINS[-1]


def _bin_from_value(v: float) -> str:
    ch = BINS[0]
    for b in BINS:
        if v >= _EDGES[b]:
            ch = b
    return ch


_RANGE_PAT = re.compile(rf"(\d+(?:\.\d+)?)\s*(?:to|-|and|through)\s*(\d+(?:\.\d+)?)\s*{_UNIT}?", re.I)
_UPPER_PAT = re.compile(rf"(?:less than|under|below|smaller than|<)\s*(\d+(?:\.\d+)?)\s*{_UNIT}?", re.I)
_LOWER_PAT = re.compile(rf"(?:more than|greater than|larger than|bigger than|over|exceeds?|exceeding|above|>)\s*(\d+(?:\.\d+)?)\s*{_UNIT}?", re.I)
_NUM_UNIT = re.compile(rf"(\d+(?:\.\d+)?)\s*{_UNIT}", re.I)
_NEG_PAT = re.compile(r"\b(no|none|not|without|absent|negative)\b", re.I)


def extract_bin(text: Optional[str]) -> str:
    """Parse free-form model VQA text into {'<5','5-10','11-20','>20','none','unparsed'}."""
    if text is None:
        return "unparsed"
    t = _norm_words(str(text).strip().lower())
    if not t:
        return "unparsed"
    cands = []
    for m in _RANGE_PAT.finditer(t):
        lo = float(m.group(1))
        hit = next((b for b in BINS if abs(_EDGES[b] - lo) < 1e-6), None)
        cands.append(hit or _bin_from_value(lo))
    for _ in _UPPER_PAT.finditer(t):
        cands.append(_LOWEST)
    for m in _LOWER_PAT.finditer(t):
        v = float(m.group(1))
        cands.append(_HIGHEST if v >= _EDGES[_HIGHEST] else _bin_from_value(v))
    if cands:
        return max(cands, key=lambda b: _EDGES[b])
    nums = [float(x) for x in _NUM_UNIT.findall(t)]
    if nums:
        return _bin_from_value(max(nums))
    if _NEG_PAT.search(t):
        return "none"
    return "unparsed"


def token_f1(pred: str, gold: str) -> float:
    """Bag-of-words token overlap F1 used in All-18 VQA lexical evaluation."""
    p = set(str(pred).lower().split())
    g = set(str(gold).lower().split())
    if not p or not g:
        return 0.0
    inter = len(p & g)
    return 0.0 if inter == 0 else 2.0 * inter / (len(p) + len(g))
