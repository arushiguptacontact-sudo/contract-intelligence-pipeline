"""CUAD v1 download + loading.

CUAD ships two label sources that we combine:
  * master_clauses.csv — one row per contract: for each of 41 categories the list of
    highlighted spans plus an "-Answer" column (normalized value or Yes/No).
  * full_contract_pdf/  — the original PDFs, grouped by contract-type folders.
"""
from __future__ import annotations

import ast
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import httpx
import pandas as pd

from contractiq.config import get_settings

ZENODO_URL = "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"


def cuad_root() -> Path:
    return get_settings().raw_dir / "CUAD_v1"


def download(force: bool = False) -> Path:
    raw = get_settings().raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "CUAD_v1.zip"
    if force or not zpath.exists():
        with httpx.stream("GET", ZENODO_URL, follow_redirects=True, timeout=300) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    if force or not (raw / "CUAD_v1" / "master_clauses.csv").exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw)
    return cuad_root()


# ---------------------------------------------------------------------------
# Contract-type normalisation: folder names differ between Part_I/II/III
# ("Affiliate_Agreements", "Affiliate Agreement", ...).
# ---------------------------------------------------------------------------
_TYPE_ALIASES = {
    "affiliate": "Affiliate",
    "agency": "Agency",
    "co_branding": "Co-Branding",
    "collaboration": "Collaboration",
    "consulting": "Consulting",
    "development": "Development",
    "distributor": "Distributor",
    "endorsement": "Endorsement",
    "franchise": "Franchise",
    "hosting": "Hosting",
    "ip": "IP",
    "joint venture": "Joint Venture",
    "license": "License",
    "maintenance": "Maintenance",
    "manufacturing": "Manufacturing",
    "marketing": "Marketing",
    "non_compete": "Non-Compete",
    "outsourcing": "Outsourcing",
    "promotion": "Promotion",
    "reseller": "Reseller",
    "service": "Service",
    "sponsorship": "Sponsorship",
    "strategic alliance": "Strategic Alliance",
    "supply": "Supply",
    "transportation": "Transportation",
}


def normalize_contract_type(folder: str) -> str:
    f = folder.lower()
    for key, val in _TYPE_ALIASES.items():
        if f.startswith(key):
            return val
    return folder


@dataclass
class CuadDoc:
    doc_id: str  # filename stem
    filename: str
    pdf_path: Path
    contract_type: str
    spans: dict[str, list[str]] = field(default_factory=dict)  # category -> gold spans
    answers: dict[str, str | None] = field(default_factory=dict)  # category -> answer col


def _parse_span_list(raw) -> list[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    try:
        val = ast.literal_eval(raw)
        return [str(s) for s in val] if isinstance(val, list) else [str(val)]
    except (ValueError, SyntaxError):
        return [str(raw)]


def _key(name: str) -> str:
    stem = unicodedata.normalize("NFKD", Path(name).stem.lower())
    stem = stem.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")


@lru_cache
def _pdf_index() -> dict[str, tuple[Path, str]]:
    idx: dict[str, tuple[Path, str]] = {}
    for p in (cuad_root() / "full_contract_pdf").rglob("*"):
        if p.suffix.lower() == ".pdf":
            idx[_key(p.name)] = (p, normalize_contract_type(p.parent.name))
    return idx


@lru_cache
def load_documents() -> dict[str, CuadDoc]:
    root = cuad_root()
    df = pd.read_csv(root / "master_clauses.csv")
    cats = [c for c in df.columns if c != "Filename" and "answer" not in c.lower()]
    answer_cols = {c: next(a for a in df.columns if a.lower().startswith(c.lower() + "-")
                          or a.lower().startswith(c.lower() + "- ")) for c in cats}
    idx = _pdf_index()
    docs: dict[str, CuadDoc] = {}
    for _, row in df.iterrows():
        fname = row["Filename"]
        k = _key(fname)
        hit = idx.get(k) or next((v for ik, v in idx.items() if ik.startswith(k)), None)
        if hit is None:
            continue
        path, ctype = hit
        doc_id = Path(fname).stem
        spans = {c: _parse_span_list(row[c]) for c in cats}
        answers = {}
        for c in cats:
            v = row[answer_cols[c]]
            answers[c] = None if pd.isna(v) or str(v).strip() in ("", "[]") else str(v).strip()
        docs[doc_id] = CuadDoc(doc_id, fname, path, ctype, spans, answers)
    return docs
