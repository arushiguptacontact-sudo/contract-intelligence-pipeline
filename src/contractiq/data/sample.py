"""Stratified document selection.

Why not random? CUAD is dominated by clean, text-native EDGAR exhibits; a random sample
would make every parser look identical. We profile every PDF (page count, text-layer
density, label richness) and deliberately stratify by:
  * contract type   — breadth across the 25 CUAD contract families
  * length bucket   — short (<10p), medium (10–30p), long (>30p)
  * messiness       — weak/absent text layer (scanned / image-only pages) gets
                      over-sampled, since that is where OCR vs multimodal diverge.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from contractiq.config import get_settings
from contractiq.data.cuad import load_documents

STATS_FILE = "doc_stats.csv"
SELECTION_FILE = "selection.csv"
SECOND_PASS_FILE = "selection_second_pass.csv"


def _profile_pdf(path: Path) -> dict:
    try:
        reader = PdfReader(str(path))
        pages = len(reader.pages)
        chars = [len((p.extract_text() or "").strip()) for p in reader.pages]
    except Exception as e:  # corrupt PDFs are themselves "messy"
        return {"pages": 0, "chars_per_page": 0.0, "low_text_page_frac": 1.0, "error": str(e)}
    low = sum(1 for c in chars if c < 200)
    return {
        "pages": pages,
        "chars_per_page": sum(chars) / max(pages, 1),
        "low_text_page_frac": low / max(pages, 1),
        "error": "",
    }


def profile_corpus(force: bool = False) -> pd.DataFrame:
    out = get_settings().data_dir / STATS_FILE
    if out.exists() and not force:
        return pd.read_csv(out)
    rows = []
    for doc in load_documents().values():
        n_pos = sum(1 for v in doc.spans.values() if v)
        rows.append({
            "doc_id": doc.doc_id,
            "contract_type": doc.contract_type,
            "n_labeled_categories": n_pos,
            **_profile_pdf(doc.pdf_path),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def _length_bucket(p: int) -> str:
    return "short" if p < 10 else ("medium" if p <= 30 else "long")


def _messiness(row) -> str:
    if row["low_text_page_frac"] >= 0.5 or row["chars_per_page"] < 500:
        return "messy"
    if row["low_text_page_frac"] >= 0.1:
        return "mixed"
    return "clean"


def select(n_test: int = 50, n_dev: int = 10, seed: int = 7, max_pages: int = 80,
           n_scanned_test: int = 15, n_scanned_dev: int = 3) -> pd.DataFrame:
    rng = random.Random(seed)
    df = profile_corpus().copy()
    df = df[(df.pages > 0) & (df.pages <= max_pages)]
    df["length_bucket"] = df.pages.map(_length_bucket)
    df["messiness"] = df.apply(_messiness, axis=1)

    chosen: list[str] = []
    # 1) Over-sample messy/mixed docs: up to 40% of the test budget.
    noisy = df[df.messiness != "clean"].sample(frac=1, random_state=seed)
    chosen += noisy.doc_id.head(int(0.4 * (n_test + n_dev))).tolist()

    # 2) Fill with round-robin over (contract_type, length_bucket) strata.
    rest = df[~df.doc_id.isin(chosen)]
    strata = {k: g.doc_id.tolist() for k, g in rest.groupby(["contract_type", "length_bucket"])}
    for ids in strata.values():
        rng.shuffle(ids)
    keys = sorted(strata)
    rng.shuffle(keys)
    while len(chosen) < n_test + n_dev and any(strata.values()):
        for k in keys:
            if strata[k] and len(chosen) < n_test + n_dev:
                chosen.append(strata[k].pop())

    sel = df[df.doc_id.isin(chosen)].copy()
    sel = sel.sample(frac=1, random_state=seed).reset_index(drop=True)
    # Dev split: stratify by messiness so prompt tuning sees noisy docs too.
    dev_ids: list[str] = []
    for _, g in sel.groupby("messiness"):
        dev_ids += g.doc_id.head(max(1, round(n_dev * len(g) / len(sel)))).tolist()
    sel["split"] = sel.doc_id.map(lambda d: "dev" if d in dev_ids[:n_dev] else "test")
    # Scanned-variant subset (see data/degrade.py): ≤30 pages to bound OCR/vision cost.
    scan_pool = sel[sel.pages <= 30]
    scan_ids = (scan_pool[scan_pool.split == "test"].doc_id.head(n_scanned_test).tolist()
                + scan_pool[scan_pool.split == "dev"].doc_id.head(n_scanned_dev).tolist())
    sel["has_scanned_variant"] = sel.doc_id.isin(scan_ids)
    sel.to_csv(get_settings().data_dir / SELECTION_FILE, index=False)
    return sel


def select_second_pass(n_tune: int = 50, n_holdout: int = 80, seed: int = 11,
                       max_pages: int = 80) -> pd.DataFrame:
    """Contracts for the second-pass experiment, none of them in the dev/test selection.

    The eight weak fields were *chosen* by their test scores, so test can neither tune the
    second pass nor fairly judge it. 'tune' and 'holdout' are plain random samples: enriching
    them for rare clauses would distort precision.
    """
    used = set(pd.read_csv(get_settings().data_dir / SELECTION_FILE).doc_id)
    df = profile_corpus().copy()
    df = df[(df.pages > 0) & (df.pages <= max_pages) & ~df.doc_id.isin(used)]
    df["length_bucket"] = df.pages.map(_length_bucket)
    df["messiness"] = df.apply(_messiness, axis=1)
    sel = df.sample(n=n_tune + n_holdout, random_state=seed).reset_index(drop=True)
    sel["split"] = ["tune"] * n_tune + ["holdout"] * n_holdout
    sel["has_scanned_variant"] = False
    sel.to_csv(get_settings().data_dir / SECOND_PASS_FILE, index=False)
    return sel


def load_selection(split: str | None = None) -> pd.DataFrame:
    """dev/test come from selection.csv, tune/holdout from selection_second_pass.csv."""
    data = get_settings().data_dir
    df = pd.read_csv(data / SELECTION_FILE)
    if (data / SECOND_PASS_FILE).exists():
        df = pd.concat([df, pd.read_csv(data / SECOND_PASS_FILE)], ignore_index=True)
    return df if split in (None, "all") else df[df.split == split]
