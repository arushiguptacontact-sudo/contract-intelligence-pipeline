"""Normalisers that put CUAD gold answers and model predictions on the same footing."""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

DateTuple = tuple[int | None, int | None, int | None]  # (year, month, day)

_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_WORD_NUM = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[“”\"'’`]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> set[str]:
    return set(norm_text(s).split())


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(len(ta | tb), 1)


# ----------------------------------------------------------------------------- dates
def _yr(y: str) -> int | None:
    if not y.isdigit():
        return None
    v = int(y)
    if len(y) == 2:
        return 2000 + v if v <= 30 else 1900 + v
    return v


def parse_gold_date(ans: str | None) -> DateTuple | str | None:
    """CUAD gold: '5/8/14', '[]/[]/2020', 'perpetual', '[]/[]/[]'."""
    if ans is None:
        return None
    a = ans.strip().lower()
    if "perpetual" in a:
        return "perpetual"
    parts = a.split("/")
    if len(parts) != 3:
        return (None, None, None)
    m, d, y = (p.strip() for p in parts)
    return (_yr(y), int(m) if m.isdigit() else None, int(d) if d.isdigit() else None)


def parse_pred_date(v: str | None) -> DateTuple | str | None:
    if v is None:
        return None
    if v.lower() == "perpetual":
        return "perpetual"
    parts = v.split("-") + [None, None]
    y, m, d = parts[:3]
    return (int(y), int(m) if m else None, int(d) if d else None)


def date_match(pred: DateTuple | str | None, gold: DateTuple | str | None) -> bool:
    if gold is None or pred is None:
        return False
    if isinstance(gold, str) or isinstance(pred, str):
        return gold == pred
    # Compare only the components the annotator could determine.
    return all(g is None or p == g for p, g in zip(pred, gold))


# ------------------------------------------------------------------------- durations
_DUR_RE = re.compile(r"(\d+(?:\.\d+)?|" + "|".join(_WORD_NUM) + r")\)?\s*(day|week|month|year)s?")


def parse_gold_duration(ans: str | None) -> list[float | str] | None:
    """'successive 1 year' -> [365]; '6 months; 12 months' -> [180, 360]; 'perpetual'."""
    if ans is None:
        return None
    a = ans.lower()
    if "perpetual" in a:
        return ["perpetual"]
    out: list[float | str] = []
    for num, unit in _DUR_RE.findall(a):
        n = float(_WORD_NUM.get(num, num))
        out.append(n * _UNIT_DAYS[unit])
    return out or None


def pred_duration_days(value: float | None, unit: str | None) -> float | str | None:
    if unit == "perpetual":
        return "perpetual"
    if value is None or unit is None:
        return None
    return value * _UNIT_DAYS[unit.rstrip("s")]


def duration_match(pred: float | str | None, gold: list[float | str] | None) -> bool:
    if pred is None or not gold:
        return False
    for g in gold:
        if isinstance(g, str) or isinstance(pred, str):
            if g == pred:
                return True
        elif abs(pred - g) <= max(0.04 * g, 1):  # 12 months ≈ 1 year
            return True
    return False


# ---------------------------------------------------------------------- jurisdiction
_JUR_STRIP = re.compile(r"\b(the|state|commonwealth|province|laws?|of|united states|usa|u s)\b")


def norm_jurisdiction(s: str) -> str:
    return re.sub(r"\s+", " ", _JUR_STRIP.sub(" ", norm_text(s))).strip()


def jurisdiction_match(pred: str | None, gold: str | None) -> bool:
    if not pred or not gold:
        return False
    p = norm_jurisdiction(pred) or norm_text(pred)
    g = norm_jurisdiction(gold) or norm_text(gold)
    if not p or not g:
        return False
    return p in g or g in p or fuzz.token_set_ratio(p, g) >= 85


# --------------------------------------------------------------------------- entities
_DEFINED_TERM = re.compile(r"\(.*?\)|[“\"].*?[”\"]")


def parse_gold_parties(ans: str | None) -> list[str]:
    """'Birch First Global Investments Inc. ("Company"); Mount ... ("MA")' -> names."""
    if not ans:
        return []
    names = []
    for part in ans.split(";"):
        n = _DEFINED_TERM.sub("", part).strip(" ,.()")
        if n and not re.search(r"referred to as|collectively", n, re.I):
            names.append(n)
    return names


def name_match(a: str, b: str, threshold: int = 85) -> bool:
    na, nb = norm_text(a), norm_text(b)
    if not na or not nb:
        return False
    return fuzz.token_set_ratio(na, nb) >= threshold


def match_lists(pred: list[str], gold: list[str], match=name_match) -> tuple[int, int, int]:
    """Greedy one-to-one matching -> (tp, fp, fn)."""
    unmatched = list(gold)
    tp = 0
    for p in pred:
        hit = next((g for g in unmatched if match(p, g)), None)
        if hit is not None:
            unmatched.remove(hit)
            tp += 1
    return tp, len(pred) - tp, len(unmatched)


# -------------------------------------------------------------------------- grounding
def is_grounded(excerpt: str, source_norm: str) -> bool:
    """Is a model 'verbatim' quote actually in the source? `source_norm` = norm_text(doc)."""
    e = norm_text(excerpt)
    if not e:
        return True
    if e in source_norm:
        return True
    probe = e[:160]
    return fuzz.partial_ratio(probe, source_norm, score_cutoff=90) >= 90
