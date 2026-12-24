"""HTTP API: upload a contract PDF, get a validated structured record back."""
from __future__ import annotations

import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from contractiq import __version__
from contractiq.config import ROOT, get_settings
from contractiq.extraction.extract import PROMPT_VERSION
from contractiq.parsing import UnreadableDocument, get_parser, parse_document
from contractiq.parsing.base import file_hash
from contractiq.pipeline import process_text
from contractiq.store.db import Store

# FastAPI's native OTel log signal is incompatible with opentelemetry 1.46's logs API;
# request spans stay on, and LLM spans come from OpenInference (observability.py).
app = FastAPI(title="contractiq", version=__version__,
              description="Contract PDFs in, validated CUAD-schema JSON out.",
              telemetry={"logs": False})

MAX_UPLOAD_MB = 25
BUNDLED_RESULTS = ROOT / "data" / "results.duckdb"  # baked into the image for /metrics


@lru_cache
def store() -> Store:
    db = get_settings().db_path
    if not Path(db).exists() and BUNDLED_RESULTS.exists():
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(BUNDLED_RESULTS, db)
    return Store(db)


class ExtractResponse(BaseModel):
    doc_id: str
    run_id: str
    parser: str
    parser_used: str
    model: str
    status: str
    attempts: int
    response_mode: str
    pages: int
    cost_usd: float
    latency_s: float
    ungrounded_fields: dict[str, int]
    validation_events: list[dict]
    record: dict


@app.get("/healthz")
def healthz():
    return {"ok": True, "version": __version__, "prompt_version": PROMPT_VERSION}


@app.post("/extract", response_model=ExtractResponse)
def extract_pdf(
    file: UploadFile = File(...),
    parser: Literal["auto", "pypdf", "docling", "llamaparse", "multimodal"] = Query(
        "auto", description="auto = pypdf, then multimodal if the PDF has no usable text"),
    model: str | None = Query(None, description="OpenRouter model id"),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "upload a .pdf file")
    m = model or get_settings().model_list[0]
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "upload.pdf"
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        if path.stat().st_size > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
        doc_id = f"upload-{file_hash(path)}"
        try:
            parsed = parse_document(parser, path, get_parser)
        except UnreadableDocument as e:
            hint = "" if parser in ("auto", "multimodal") else "; try parser=auto"
            raise HTTPException(422, f"no usable text: {e}{hint}") from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"parse failed: {e}") from e
    res = process_text(parsed.text, m, session=doc_id, doc_id=doc_id, parser=parser,
                       parser_used=parsed.parser, variant="api")
    run_id = store().write_run(doc_id=doc_id, variant="api", parser=parser, model=m,
                               parsed=parsed, result=res, prompt_version=PROMPT_VERSION)
    return ExtractResponse(
        doc_id=doc_id, run_id=run_id, parser=parser, parser_used=parsed.parser, model=m, status=res.status,
        attempts=res.attempts, response_mode=res.response_mode, pages=parsed.pages,
        cost_usd=round(res.cost_usd + parsed.total_cost_usd, 6),
        latency_s=round(time.perf_counter() - t0, 2), ungrounded_fields=res.ungrounded,
        validation_events=[e.__dict__ for e in res.events], record=res.record,
    )


@app.get("/documents/{run_id}")
def get_run(run_id: str):
    df = store().df("SELECT * EXCLUDE (record), record FROM runs WHERE run_id = ?", [run_id])
    if df.empty:
        raise HTTPException(404, "unknown run_id")
    row = df.iloc[0].to_dict()
    return {k: (None if v != v else v) if isinstance(v, float) else v for k, v in row.items()}


@app.get("/metrics")
def metrics():
    """Evaluation summary (per configuration) from the benchmark runs."""
    cfg = store().df("SELECT * FROM v_config_summary WHERE variant != 'api'")
    by_type = store().df("""SELECT parser, model, variant, field_type,
            2*sum(tp)/nullif(2*sum(tp)+sum(fp)+sum(fn),0) AS f1
        FROM v_scores GROUP BY ALL ORDER BY ALL""")
    return {"configs": cfg.fillna(0).to_dict(orient="records"),
            "by_field_type": by_type.fillna(0).to_dict(orient="records")}
