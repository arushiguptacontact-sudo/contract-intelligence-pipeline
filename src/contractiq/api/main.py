"""HTTP API: upload a contract PDF, get a validated structured record back."""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel

from contractiq import __version__
from contractiq.config import get_settings
from contractiq.extraction.extract import PROMPT_VERSION
from contractiq.extraction.llm import BudgetExceeded
from contractiq.extraction.second_pass import WEAK_FIELDS
from contractiq.parsing import UnreadableDocument, get_parser, parse_document
from contractiq.parsing.base import file_hash
from contractiq.pipeline import process_text
from contractiq.schema.contract import FIELDS, FIELDS_BY_KEY
from contractiq.store.db import Store

log = logging.getLogger(__name__)

# FastAPI's native OTel log signal is incompatible with opentelemetry 1.46's logs API;
# request spans stay on, and LLM spans come from OpenInference (observability.py).
app = FastAPI(title="contractiq", version=__version__,
              description="Contract PDFs in, validated CUAD-schema JSON out.",
              telemetry={"logs": False})

MAX_UPLOAD_MB = 25
IMAGE_TYPES = (".jpg", ".jpeg", ".png")
UI = Path(__file__).parent / "static" / "index.html"


@lru_cache
def store() -> Store:
    db = get_settings().db_path
    bundled = get_settings().data_dir / "results.duckdb"  # baked into the image for /metrics
    if not Path(db).exists() and bundled.exists():
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bundled, db)
    return Store(db)


class ExtractResponse(BaseModel):
    doc_id: str
    run_id: str
    parser: str
    parser_used: str
    fallback_reason: str | None
    model: str
    status: str
    attempts: int
    response_mode: str
    pages: int
    pages_total: int            # more than `pages` if the document was cut at the page limit
    second_pass: bool
    cost_usd: float
    latency_s: float
    ungrounded_fields: dict[str, int]
    validation_events: list[dict]
    reasoning: dict[str, str]
    record: dict


class Review(BaseModel):
    field: str
    correct: bool | None        # null clears an earlier verdict


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(UI, media_type="text/html")


@app.get("/healthz")
def healthz():
    return {"ok": True, "version": __version__, "prompt_version": PROMPT_VERSION}


@app.get("/options")
def options():
    """What this deployment can run, and how fields are labelled. Used by the UI."""
    parsers = ["auto", "pypdf", "multimodal"]
    if find_spec("docling"):
        parsers.append("docling")
    if get_settings().llama_cloud_api_key and find_spec("llama_cloud"):
        parsers.append("llamaparse")
    return {"parsers": parsers, "models": get_settings().model_list,
            "tracing": bool(get_settings().arize_space_id and get_settings().arize_api_key),
            "max_pages": get_settings().multimodal_max_pages, "max_upload_mb": MAX_UPLOAD_MB,
            "fields": [{"key": f.key, "label": f.cuad, "type": f.ftype.value,
                        "description": f.description, "weak": f.key in WEAK_FIELDS} for f in FIELDS]}


def _save_upload(files: list[UploadFile], folder: Path) -> Path:
    """Write the upload to disk as one PDF. Photos or scanned images become its pages, in order."""
    names = [(f.filename or "").lower() for f in files]
    path, total, saved = folder / "upload.pdf", 0, []
    is_pdf = len(files) == 1 and names[0].endswith(".pdf")
    if not is_pdf and not all(n.endswith(IMAGE_TYPES) for n in names):
        raise HTTPException(415, "upload one .pdf file, or one or more .jpg / .png page images")
    for i, f in enumerate(files):
        dest = path if is_pdf else folder / f"page{i}"
        with open(dest, "wb") as out:
            while chunk := f.file.read(1 << 20):
                total += len(chunk)
                if total > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"upload larger than {MAX_UPLOAD_MB} MB")
                out.write(chunk)
        saved.append(dest)
    if is_pdf:
        return path
    try:
        pages = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in saved]
        # Treat every image as an 11-inch-high page so rendering keeps a sensible resolution.
        pages[0].save(path, "PDF", save_all=True, append_images=pages[1:],
                      resolution=max(pages[0].height / 11, 72))
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise HTTPException(422, f"could not read the image: {e}") from e
    return path


@app.post("/extract", response_model=ExtractResponse)
def extract_pdf(
    file: list[UploadFile] = File(..., description="One PDF, or page images (.jpg/.png) in order"),
    parser: Literal["auto", "pypdf", "docling", "llamaparse", "multimodal"] = Query(
        "auto", description="auto = pypdf, then multimodal if the PDF has no usable text"),
    model: str | None = Query(None, description="OpenRouter model id"),
    second_pass: bool = Query(True, description="re-read the eight weak fields with a focused prompt"),
):
    m = model or get_settings().model_list[0]
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        path = _save_upload(file, Path(td))
        doc_id = f"upload-{file_hash(path)}"
        try:
            parsed = parse_document(parser, path, get_parser)
        except UnreadableDocument as e:
            hint = "" if parser in ("auto", "multimodal") else "; try parser=auto"
            raise HTTPException(422, f"no usable text: {e}{hint}") from e
        except BudgetExceeded as e:
            raise HTTPException(503, str(e)) from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"parse failed: {e}") from e
    try:
        res = process_text(parsed.text, m, session=doc_id, doc_id=doc_id, parser=parser,
                           parser_used=parsed.parser, variant="api", second_pass=second_pass)
    except BudgetExceeded as e:
        raise HTTPException(503, str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("extraction failed")
        raise HTTPException(502, f"extraction failed: {str(e)[:300]}") from e
    run_id = store().write_run(doc_id=doc_id, variant="api", parser=parser, model=m,
                               parsed=parsed, result=res, prompt_version=PROMPT_VERSION)
    return ExtractResponse(
        doc_id=doc_id, run_id=run_id, parser=parser, parser_used=parsed.parser,
        fallback_reason=parsed.meta.get("fallback_reason"), model=m, status=res.status,
        attempts=res.attempts, response_mode=res.response_mode, pages=parsed.pages,
        pages_total=parsed.meta.get("total_pages", parsed.pages),
        second_pass=res.second_pass_version is not None,
        cost_usd=round(res.cost_usd + parsed.total_cost_usd, 6),
        latency_s=round(time.perf_counter() - t0, 2), ungrounded_fields=res.ungrounded,
        validation_events=[e.__dict__ for e in res.events], reasoning=res.reasoning,
        record=res.record,
    )


@app.put("/documents/{run_id}/review")
def review_field(run_id: str, review: Review):
    """Record whether a person judged one extracted field right or wrong."""
    if review.field not in FIELDS_BY_KEY:
        raise HTTPException(422, f"unknown field {review.field!r}")
    if store().df("SELECT 1 FROM runs WHERE run_id = ?", [run_id]).empty:
        raise HTTPException(404, "unknown run_id")
    store().write_review(run_id, review.field, review.correct)
    return {"ok": True}


@app.get("/reviews")
def reviews():
    """Accuracy on uploaded documents, from people's right/wrong verdicts."""
    df = store().df("""SELECT v.field, coalesce(r.parser_used, r.parser) AS parser_used,
                              count(*) AS checked, sum(v.correct::INT)::INT AS correct
                       FROM reviews v JOIN runs r USING (run_id) GROUP BY ALL ORDER BY ALL""")
    n = store().df("SELECT count(DISTINCT run_id) AS n FROM reviews").n[0]
    return {"documents": int(n), "checked": int(df.checked.sum()), "correct": int(df.correct.sum()),
            "by_field": df.to_dict(orient="records")}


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
    cfg = store().df("SELECT * FROM v_config_summary WHERE variant != 'api' AND parser != 'auto'")
    by_type = store().df("""SELECT parser, model, variant, field_type,
            2*sum(tp)/nullif(2*sum(tp)+sum(fp)+sum(fn),0) AS f1
        FROM v_scores WHERE parser != 'auto' GROUP BY ALL ORDER BY ALL""")
    return {"configs": cfg.fillna(0).to_dict(orient="records"),
            "by_field_type": by_type.fillna(0).to_dict(orient="records")}
