"""Document-level bootstrap for macro-F1, so comparisons come with uncertainty.

Resampling unit is the *document* (fields within a contract are correlated). Paired
comparisons reuse the same resampled document sets for both configurations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _tensors(scores: pd.DataFrame, docs: list[str]) -> tuple[np.ndarray, ...]:
    sub = scores[scores.doc_id.isin(docs)]
    out = []
    for k in ("tp", "fp", "fn"):
        piv = sub.pivot_table(index="doc_id", columns="field", values=k, aggfunc="sum")
        out.append(piv.reindex(index=docs).fillna(0).values)
    return tuple(out)


def _macro_f1(w: np.ndarray, T, F, N) -> np.ndarray:
    t, f, n = w @ T, w @ F, w @ N
    d = 2 * t + f + n
    f1 = np.where(d > 0, 2 * t / np.where(d > 0, d, 1), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(f1, axis=-1)


def bootstrap_draws(scores: pd.DataFrame, docs: list[str], B: int = 2000, seed: int = 0):
    """Return (point_estimate, draws[B]) of macro-F1 over `docs`."""
    docs = sorted(docs)
    T, F, N = _tensors(scores, docs)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(docs), [1 / len(docs)] * len(docs), size=B)
    return float(_macro_f1(np.ones(len(docs)), T, F, N)), _macro_f1(W, T, F, N)


def ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2 * 100
    return float(np.percentile(draws, a)), float(np.percentile(draws, 100 - a))
