"""Convert CUAD gold labels into a ContractExtraction-shaped record.

Used to sanity-check the scorer (gold-as-prediction must score F1 == 1.0) and as an upper
bound in the report.
"""
from __future__ import annotations

from contractiq.data.cuad import CuadDoc
from contractiq.eval import normalize as N
from contractiq.schema.contract import FIELDS, FieldType


def _iso(t) -> str | None:
    if t is None:
        return None
    if t == "perpetual":
        return "perpetual"
    y, m, d = t
    if y is None:
        return None
    if m is None:
        return f"{y:04d}"
    return f"{y:04d}-{m:02d}" + (f"-{d:02d}" if d else "")


def gold_record(doc: CuadDoc) -> dict:
    rec: dict = {}
    for s in FIELDS:
        spans = doc.spans.get(s.cuad, [])
        ans = doc.answers.get(s.cuad)
        if s.ftype is FieldType.CLAUSE:
            present = ans == "Yes" if ans in ("Yes", "No") else bool(spans)
            rec[s.key] = {"present": present, "excerpts": spans if present else []}
        elif s.key == "parties":
            rec[s.key] = {"names": N.parse_gold_parties(ans), "excerpts": spans}
        elif s.ftype is FieldType.DATE:
            v = _iso(N.parse_gold_date(ans))
            if v is None and spans:
                v = "1900"  # highlighted but un-normalisable: any value is accepted
            rec[s.key] = {"value": v, "excerpts": spans}
        elif s.ftype is FieldType.DURATION:
            g = N.parse_gold_duration(ans)
            if g and g[0] == "perpetual":
                rec[s.key] = {"value": None, "unit": "perpetual", "excerpts": spans}
            elif g:
                rec[s.key] = {"value": g[0], "unit": "days", "excerpts": spans}
            else:
                rec[s.key] = {"value": 1 if spans else None, "unit": "days" if spans else None,
                              "excerpts": spans}
        else:
            v = ans if ans else (spans[0] if spans else None)
            rec[s.key] = {"value": v, "excerpts": spans}
    return rec
