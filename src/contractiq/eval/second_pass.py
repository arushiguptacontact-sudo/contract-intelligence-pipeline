"""Before/after comparison for the second pass, paired on the same contracts."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from contractiq.data.cuad import load_documents
from contractiq.eval.score import score_document
from contractiq.eval.stats import bootstrap_draws, ci
from contractiq.extraction.second_pass import SECOND_PASS_VERSION, WEAK_FIELDS, merge
from contractiq.store.db import Store


@dataclass
class Comparison:
    table: pd.DataFrame     # one row per weak field, before and after
    summary: dict
    before: pd.DataFrame    # per (doc, field) scores
    after: pd.DataFrame


def load_pairs(store: Store, split: str, model: str, parser: str, version: int) -> pd.DataFrame:
    return store.df("""SELECT r.doc_id, r.record, s.fields, s.cost_usd, s.latency_s, s.status,
                              r.extract_cost_usd AS first_cost, r.extract_latency_s AS first_latency
                       FROM v_runs r JOIN second_pass s ON s.base_run_id = r.run_id
                       WHERE r.split = ? AND r.model = ? AND r.parser = ? AND s.version = ?
                         AND s.error IS NULL AND r.variant = 'original'""",
                    [split, model, parser, version])


def _prf(d: pd.DataFrame) -> tuple[float, float, float]:
    tp, fp, fn = d.tp.sum(), d.fp.sum(), d.fn.sum()
    return (tp / (tp + fp) if tp + fp else np.nan, tp / (tp + fn) if tp + fn else np.nan,
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)


def _delta(before: pd.DataFrame, after: pd.DataFrame, docs: list[str]) -> dict:
    b, bd = bootstrap_draws(before, docs)
    a, ad = bootstrap_draws(after, docs)
    lo, hi = ci(ad - bd)
    return {"before": round(b, 3), "after": round(a, 3), "diff": round(a - b, 3),
            "ci_low": round(lo, 3), "ci_high": round(hi, 3)}


def compare(store: Store, split: str, model: str, parser: str, version: int = SECOND_PASS_VERSION,
            merge_fn=merge) -> Comparison:
    docs, pairs = load_documents(), load_pairs(store, split, model, parser, version)
    before, after = [], []
    for p in pairs.itertuples():
        first = json.loads(p.record)
        before += [asdict(s) for s in score_document(docs[p.doc_id], first)]
        after += [asdict(s) for s in score_document(docs[p.doc_id],
                                                    merge_fn(first, json.loads(p.fields)))]
    b, a = pd.DataFrame(before), pd.DataFrame(after)
    rows = []
    for k in WEAK_FIELDS:
        x, y = b[b.field == k], a[a.field == k]
        (p1, r1, f1), (p2, r2, f2) = _prf(x), _prf(y)
        rows.append({"field": k, "support": int(x.gold_present.sum()), "p_before": p1, "r_before": r1,
                     "f1_before": f1, "p_after": p2, "r_after": r2, "f1_after": f2, "change": f2 - f1})
    ids = sorted(pairs.doc_id)
    weak_b, weak_a = b[b.field.isin(WEAK_FIELDS)], a[a.field.isin(WEAK_FIELDS)]
    summary = {
        "split": split, "docs": len(ids), "version": version,
        "weak_fields_macro_f1": _delta(weak_b, weak_a, ids), "all_fields_macro_f1": _delta(b, a, ids),
        "weak_false_positives": [int(weak_b.fp.sum()), int(weak_a.fp.sum())],
        "weak_false_negatives": [int(weak_b.fn.sum()), int(weak_a.fn.sum())],
        "first_pass_cost": round(float(pairs.first_cost.mean()), 5),
        "second_pass_cost": round(float(pairs.cost_usd.mean()), 5),
        "first_pass_latency_s": round(float(pairs.first_latency.mean()), 1),
        "second_pass_latency_s": round(float(pairs.latency_s.mean()), 1),
        "status": pairs.status.value_counts().to_dict(),
    }
    return Comparison(pd.DataFrame(rows), summary, b, a)
