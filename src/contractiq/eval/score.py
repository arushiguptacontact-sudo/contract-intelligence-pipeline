"""Per-field precision / recall against CUAD gold labels.

Scoring rule (standard IE convention): for every (document, field)
  * TP — model produced a value and it matches gold
  * FP — model produced a value that is wrong or gold says the field is absent
  * FN — gold has the field and the model missed it or got it wrong
A wrong value therefore counts as both an FP and an FN.

Value matching depends on field type:
  clause        presence only (Yes/No)
  date          component-wise match on what the annotator could determine
  duration      converted to days, ±4% tolerance (12 months == 1 year)
  jurisdiction  normalized string / fuzzy containment
  entity        Document Name: fuzzy match; Parties: party-level greedy matching

Evidence (span) quality is scored separately: a predicted excerpt counts as supported if
its token-Jaccard with any gold span is >= 0.5 (the CUAD paper's threshold), or it is
contained in a gold span / contains one.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from contractiq.data.cuad import CuadDoc
from contractiq.eval import normalize as N
from contractiq.schema.contract import FIELDS, FieldSpec, FieldType


@dataclass
class FieldScore:
    doc_id: str
    field: str
    field_type: str
    gold_present: bool
    pred_present: bool
    tp: int
    fp: int
    fn: int
    ev_pred: int = 0      # predicted excerpts
    ev_pred_hit: int = 0  # predicted excerpts that match a gold span
    ev_gold: int = 0      # gold spans
    ev_gold_hit: int = 0  # gold spans covered by a predicted excerpt


def _span_hit(a: str, b: str) -> bool:
    na, nb = N.norm_text(a), N.norm_text(b)
    if not na or not nb:
        return False
    return N.jaccard(a, b) >= 0.5 or (len(na) > 20 and (na in nb or nb in na))


def _evidence(pred_ex: list[str], gold_spans: list[str]) -> tuple[int, int, int, int]:
    ph = sum(1 for p in pred_ex if any(_span_hit(p, g) for g in gold_spans))
    gh = sum(1 for g in gold_spans if any(_span_hit(p, g) for p in pred_ex))
    return len(pred_ex), ph, len(gold_spans), gh


def _gold_clause_present(doc: CuadDoc, spec: FieldSpec) -> bool:
    ans = doc.answers.get(spec.cuad)
    if ans in ("Yes", "No"):
        return ans == "Yes"
    return bool(doc.spans.get(spec.cuad))


def score_field(doc: CuadDoc, spec: FieldSpec, pred: dict) -> FieldScore:
    gold_spans = doc.spans.get(spec.cuad, [])
    ans = doc.answers.get(spec.cuad)
    excerpts = pred.get("excerpts") or []

    if spec.ftype is FieldType.CLAUSE:
        g, p = _gold_clause_present(doc, spec), bool(pred.get("present"))
        correct = g and p
        tp, fp, fn = int(correct), int(p and not g), int(g and not p)
    elif spec.key == "parties":
        gold_names = N.parse_gold_parties(ans) if ans else []
        names = pred.get("names") or []
        g, p = bool(gold_names or gold_spans), bool(names)
        if gold_names:
            tp, fp, fn = N.match_lists(names, gold_names)
        else:
            tp, fp, fn = 0, len(names), 0
    else:
        value = pred.get("value")
        if spec.ftype is FieldType.DURATION:
            pv = N.pred_duration_days(value, pred.get("unit"))
        else:
            pv = value
        p = pv is not None
        g = bool(gold_spans) or ans is not None
        if not (g and p):
            correct = False
        elif ans is None:
            # Annotator highlighted a span but could not normalise a value
            # (e.g. "effective upon execution"); any grounded answer is accepted.
            correct = True
        elif spec.ftype is FieldType.DATE:
            correct = N.date_match(N.parse_pred_date(pv), N.parse_gold_date(ans))
        elif spec.ftype is FieldType.DURATION:
            correct = N.duration_match(pv, N.parse_gold_duration(ans))
        elif spec.ftype is FieldType.JURISDICTION:
            correct = N.jurisdiction_match(pv, ans)
        else:  # document_name
            correct = N.name_match(pv, ans)
        tp, fp, fn = int(correct), int(p and not correct), int(g and not correct)

    ev = _evidence(excerpts, gold_spans)
    return FieldScore(doc.doc_id, spec.key, spec.ftype.value, g, p, tp, fp, fn, *ev)


def score_document(doc: CuadDoc, record: dict) -> list[FieldScore]:
    return [score_field(doc, s, record.get(s.key) or {}) for s in FIELDS]


def _prf(df: pd.DataFrame) -> pd.Series:
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    evp = df.ev_pred_hit.sum() / df.ev_pred.sum() if df.ev_pred.sum() else float("nan")
    evr = df.ev_gold_hit.sum() / df.ev_gold.sum() if df.ev_gold.sum() else float("nan")
    return pd.Series({"precision": p, "recall": r, "f1": f, "support": int(df.gold_present.sum()),
                      "evidence_precision": evp, "evidence_recall": evr,
                      "tp": int(tp), "fp": int(fp), "fn": int(fn)})


def aggregate(scores: list[FieldScore] | pd.DataFrame, by: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(s) for s in scores]) if isinstance(scores, list) else scores
    return df.groupby(by).apply(_prf, include_groups=False).reset_index()


def macro_f1(scores_df: pd.DataFrame) -> float:
    """Mean of per-field F1 (fields with no gold support and no predictions are skipped)."""
    per = aggregate(scores_df, ["field"])
    return float(per.f1.dropna().mean())
