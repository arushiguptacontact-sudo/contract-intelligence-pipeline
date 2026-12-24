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
from contractiq.extraction.extract import (
    PROMPT_VERSION, ExtractionResult, ValidationEvent, _grounding, extract,
)
from contractiq.extraction import second_pass as second_pass_mod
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


def process_text(text: str, model: str, *, session: str = "adhoc", second_pass: bool = False,
                 **meta) -> ExtractionResult:
    setup_tracing()
    with trace_context(session, model=model, **meta):
        res = extract(text, model)
        return _refine(res, text, model) if second_pass else res


def _refine(res: ExtractionResult, text: str, model: str) -> ExtractionResult:
    """Re-read the weak fields. If that fails, the first-pass record is still good: keep it."""
    try:
        sp = second_pass_mod.review(text, model)
    except Exception as e:  # noqa: BLE001
        log.warning("second pass failed, keeping first pass: %s", e)
        res.events.append(ValidationEvent(0, "second_pass_failed", None, str(e)[:300]))
        return res
    res.record = second_pass_mod.merge(res.record, sp.fields)
    # First-pass grounding results are stale for replaced fields: check the merged record.
    res.ungrounded, grounding = _grounding(res.record, text)
    res.events = [e for e in res.events if e.stage != "grounding"] + sp.events + grounding
    res.second_pass_version, res.reasoning = second_pass_mod.SECOND_PASS_VERSION, sp.reasoning
    res.cost_usd += sp.cost_usd
    res.latency_s += sp.latency_s
    res.prompt_tokens += sp.prompt_tokens
    res.completion_tokens += sp.completion_tokens
    return res


def run_second_pass(split: str, model: str, store: Store, *, parser: str, variant: str = "original",
                    workers: int = 4) -> dict:
    """Second pass over stored first-pass runs. The first pass is not paid for again."""
    setup_tracing()
    docs, version = load_documents(), second_pass_mod.SECOND_PASS_VERSION
    base = store.df("""SELECT run_id, doc_id FROM v_runs r WHERE split = ? AND model = ? AND parser = ?
                       AND variant = ? AND NOT EXISTS (SELECT 1 FROM second_pass s WHERE
                       s.base_run_id = r.run_id AND s.version = ? AND s.error IS NULL)""",
                    [split, model, parser, variant, version])
    stats = {"planned": len(base), "ok": 0, "error": 0}
    before = spend_guard().spent

    def _one(run_id: str, doc_id: str) -> bool:
        try:
            parsed = parse_document(parser, source_path(docs[doc_id], variant), get_parser)
            with trace_context(f"{doc_id}|second_pass", model=model, doc_id=doc_id, parser=parser):
                res = second_pass_mod.review(parsed.text, model)
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            log.warning("second pass failed %s: %s", doc_id, e)
            store.write_second_pass(run_id, version, model, error=str(e)[:2000])
            return False
        store.write_second_pass(run_id, version, model, res)
        return True

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_one, r.run_id, r.doc_id) for r in base.itertuples()]
        try:
            for fut in as_completed(futs):
                stats["ok" if fut.result() else "error"] += 1
        except BudgetExceeded as e:
            for f in futs:
                f.cancel()
            stats["stopped"] = str(e)
    stats["spent_usd"] = round(spend_guard().spent - before, 4)
    return stats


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
