from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich import print
from rich.table import Table

from contractiq.config import get_settings

app = typer.Typer(add_completion=False, help="Contract document-intelligence pipeline (CUAD).")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


@app.command()
def download(force: bool = False):
    """Download and unzip CUAD v1 from Zenodo into data/raw/."""
    from contractiq.data.cuad import download as dl
    print(f"CUAD at {dl(force)}")


@app.command()
def select(n_test: int = 50, n_dev: int = 10, seed: int = 7):
    """Profile every PDF and write the stratified selection to data/selection.csv."""
    from contractiq.data.sample import select as sel
    from contractiq.store.db import Store
    df = sel(n_test=n_test, n_dev=n_dev, seed=seed)
    Store().upsert_documents(df)
    print(df.groupby(["split", "messiness"]).size().to_string())
    print(f"{df.contract_type.nunique()} contract types, "
          f"{int(df.has_scanned_variant.sum())} docs get a scanned variant")


@app.command()
def scan(split: str = "all"):
    """Create synthetic scanned (image-only) variants for the selected subset."""
    from contractiq.data.cuad import load_documents
    from contractiq.data.degrade import make_scanned
    from contractiq.data.sample import load_selection
    docs = load_documents()
    sel = load_selection(split)
    for doc_id in sel[sel.has_scanned_variant].doc_id:
        print(make_scanned(docs[doc_id].pdf_path, doc_id))


@app.command()
def models(models: str = typer.Option(None, help="comma-separated OpenRouter ids")):
    """Validate model ids against OpenRouter and show prices."""
    from contractiq.extraction.llm import model_catalog, supports_images, validate_models
    ids = models.split(",") if models else get_settings().model_list
    validate_models(ids)
    t = Table("model", "$/M in", "$/M out", "context", "vision")
    for m in ids:
        info = model_catalog()[m]
        p = info["pricing"]
        t.add_row(m, f"{float(p['prompt']) * 1e6:.2f}", f"{float(p['completion']) * 1e6:.2f}",
                  str(info.get("context_length")), str(supports_images(m)))
    print(t)


@app.command()
def run(
    parsers: str = typer.Option(
        "auto", help="comma-separated: auto, pypdf, docling, llamaparse, multimodal. "
                     "auto = pypdf, then multimodal if the PDF has no usable text"),
    models: str = typer.Option(None, help="comma-separated OpenRouter ids (default: CIQ_MODELS)"),
    split: str = "test",
    variants: str = "original",
    limit: int = typer.Option(0, help="max docs (0 = all)"),
    workers: int = 4,
    max_spend: float = typer.Option(None, help="override CIQ_MAX_SPEND_USD"),
    scanned_subset: bool = typer.Option(
        False, help="only docs that have a scanned variant (both variants), to bound cost"),
    gate: bool = typer.Option(
        True, help="store unreadable parses as errors; --no-gate extracts from them anyway "
                   "(only for benchmarking raw parsers)"),
):
    """Run the parser x model x variant grid; results land in DuckDB."""
    from contractiq.data.sample import load_selection
    from contractiq.extraction.llm import spend_guard, validate_models
    from contractiq.pipeline import Job, run_grid
    from contractiq.store.db import Store

    model_ids = models.split(",") if models else get_settings().model_list
    validate_models(model_ids)
    if max_spend is not None:
        spend_guard().cap = max_spend
    sel = load_selection(split)
    if scanned_subset:
        sel = sel[sel.has_scanned_variant]
    if limit:
        sel = sel.head(limit)
    store = Store()
    store.upsert_documents(load_selection("all"))
    jobs = []
    for v in variants.split(","):
        rows = sel if v == "original" else sel[sel.has_scanned_variant]
        for doc_id in rows.doc_id:
            for p in parsers.split(","):
                for m in model_ids:
                    jobs.append(Job(doc_id, v, p, m))
    print(f"{len(jobs)} jobs  (spend cap ${spend_guard().cap:.2f})")
    print(run_grid(jobs, store, workers=workers, gate=gate))


@app.command("second-pass")
def second_pass(split: str = "holdout", parser: str = "auto", model: str = typer.Option(None),
                workers: int = 4, max_spend: float = typer.Option(None)):
    """Re-read the eight weak fields for stored first-pass runs, then print before/after F1."""
    from contractiq.eval.second_pass import compare
    from contractiq.extraction.llm import spend_guard
    from contractiq.pipeline import run_second_pass
    from contractiq.store.db import Store
    if max_spend is not None:
        spend_guard().cap = max_spend
    m, store = model or get_settings().model_list[0], Store()
    print(run_second_pass(split, m, store, parser=parser, workers=workers))
    c = compare(store, split, m, parser)
    print(c.table.round(3).to_string(index=False))
    print(c.summary)


@app.command("select-second-pass")
def select_second_pass():
    """Draw the tune/holdout contracts for the second pass from contracts not yet used."""
    from contractiq.data.sample import select_second_pass as sel
    print(sel().groupby("split").size().to_string())


@app.command()
def summary():
    """Print the headline config summary from DuckDB."""
    from contractiq.store.db import Store
    df = Store().df("SELECT * FROM v_config_summary")
    with __import__("pandas").option_context("display.width", 200, "display.max_columns", 30):
        print(df.round(4).to_string(index=False))


@app.command()
def report(out: Path = Path("REPORT.md")):
    """Generate REPORT.md and charts in reports/ from DuckDB."""
    from contractiq.report import build_report
    print(f"wrote {build_report(out)}")


@app.command()
def extract(pdf: Path, parser: str = "auto", model: str = typer.Option(None),
            second_pass: bool = typer.Option(True, help="re-read the eight weak fields")):
    """Extract a single PDF and print the JSON record."""
    from contractiq.parsing import UnreadableDocument, get_parser, parse_document
    from contractiq.pipeline import process_text
    m = model or get_settings().model_list[0]
    try:
        parsed = parse_document(parser, pdf, get_parser)
    except UnreadableDocument as e:
        print(f"[red]unreadable:[/red] {e}")
        raise typer.Exit(1) from e
    res = process_text(parsed.text, m, parser=parser, doc_id=pdf.stem, second_pass=second_pass)
    print(json.dumps({"status": res.status, "parser_used": parsed.parser, "cost_usd": res.cost_usd + parsed.total_cost_usd,
                      "record": res.record}, indent=2))


if __name__ == "__main__":
    app()
