"""Orchestration: parse -> extract -> validate -> score -> persist."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from rich.progress import Progress

from contractiq.data.cuad import CuadDoc, load_documents
from contractiq.data.degrade import make_scanned
from contractiq.eval.score import score_document
from contractiq.extraction.extract import PROMPT_VERSION, ExtractionResult, extract
from contractiq.extraction.llm import BudgetExceeded, spend_guard
from contractiq.observability import setup_tracing, trace_context
from contractiq.parsing import AUTO, ParsedDoc, get_parser, parse_document, parsers_needed
from contractiq.store.db import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    doc_id: str
    variant: str  # original | scanned
    parser: str  # one of PARSERS, or 'auto' (pypdf, then multimodal if unreadable)
    model: str


def source_path(doc: CuadDoc, variant: str) -> Path:
    return doc.pdf_path if variant == "original" else make_scanned(doc.pdf_path, doc.doc_id)


def process_text(text: str, model: str, *, session: str = "adhoc", **meta) -> ExtractionResult:
    setup_tracing()
    with trace_context(session, model=model, **meta):
        return extract(text, model)


def run_grid(jobs: list[Job], store: Store, workers: int = 4, gate: bool = True) -> dict:
    """Run every job. With `gate`, a document whose parser finds no usable text is stored as an
    error (never as an empty record); parser='auto' retries it with the multimodal parser first.
    """
    setup_tracing()
    docs = load_documents()
    todo = [j for j in jobs if not store.has_run(j.doc_id, j.variant, j.parser, j.model, PROMPT_VERSION)]
    stats = {"planned": len(jobs), "skipped_done": len(jobs) - len(todo), "ok": 0, "error": 0}

    # Stage 1: parse each unique (doc, variant, parser) once. Docling runs serially
    # (heavy models, not thread-safe); API parsers run concurrently.
    parse_keys = sorted({(j.doc_id, j.variant, j.parser) for j in todo})
    parsed: dict[tuple, ParsedDoc | Exception] = {}
    parsers = {p: get_parser(p) for k in parse_keys for p in parsers_needed(k[2])}

    def _parse(key):
        doc_id, variant, pname = key
        try:
            return key, parse_document(
                pname, source_path(docs[doc_id], variant), parsers.__getitem__, gate=gate)
        except Exception as e:  # noqa: BLE001
            log.warning("parse failed %s: %s", key, e)
            return key, e

    with Progress() as prog:
        t = prog.add_task("parsing", total=len(parse_keys))
        serial = [k for k in parse_keys if k[2] == "docling"]
        for k in serial:
            parsed.update([_parse(k)])
            prog.advance(t)
        with ThreadPoolExecutor(workers) as ex:
            for fut in as_completed([ex.submit(_parse, k) for k in parse_keys if k not in serial]):
                parsed.update([fut.result()])
                prog.advance(t)

        stats["sent_to_multimodal"] = sum(
            k[2] == AUTO and isinstance(p, ParsedDoc) and "fallback_reason" in p.meta
            for k, p in parsed.items())

        # Stage 2: extraction + scoring, concurrent across documents.
        t2 = prog.add_task("extracting", total=len(todo))

        def _extract(job: Job):
            p = parsed[(job.doc_id, job.variant, job.parser)]
            if isinstance(p, Exception):
                store.write_run(**job.__dict__, prompt_version=PROMPT_VERSION, error=f"parse: {p}")
                return False
            try:
                res = process_text(p.text, job.model, session=f"{job.doc_id}|{job.variant}",
                                   doc_id=job.doc_id, parser=job.parser, parser_used=p.parser,
                                   variant=job.variant)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                log.warning("extract failed %s: %s", job, e)
                store.write_run(**job.__dict__, prompt_version=PROMPT_VERSION, parsed=p, error=f"extract: {e}"[:2000])
                return False
            scores = score_document(docs[job.doc_id], res.record)
            store.write_run(**job.__dict__, prompt_version=PROMPT_VERSION, parsed=p, result=res, scores=scores,
                            ungrounded=res.ungrounded)
            return True

        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(_extract, j) for j in todo]
            try:
                for fut in as_completed(futs):
                    stats["ok" if fut.result() else "error"] += 1
                    prog.advance(t2)
            except BudgetExceeded as e:
                for f in futs:
                    f.cancel()
                stats["stopped"] = str(e)
    stats["spent_usd"] = round(spend_guard().spent, 4)
    return stats
