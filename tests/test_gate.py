"""Parse-quality gate: scans go to the multimodal parser, unreadable text never reaches the LLM."""
import json

import pytest

from contractiq import config, pipeline
from contractiq.extraction.extract import PROMPT_VERSION, ExtractionResult
from contractiq.extraction.llm import BudgetExceeded
from contractiq.parsing import UnreadableDocument, parse_document
from contractiq.parsing.base import ParsedDoc
from contractiq.parsing.gate import chars_per_page, is_readable
from contractiq.pipeline import Job, run_grid
from contractiq.schema.contract import FIELDS, empty_field
from contractiq.store.db import Store

CONTRACT = "This Agreement is governed by the laws of the State of New York. " * 5
SCAN = "\n\n".join(f"[page {i}]\n" for i in range(1, 11))  # what pypdf returns for a 10-page scan


class Fake:
    def __init__(self, name, text, pages=1, cost=0.0):
        self.name, self.text, self.pages, self.cost, self.calls = name, text, pages, cost, 0

    def parse(self, path):
        self.calls += 1
        if isinstance(self.text, Exception):
            raise self.text
        return ParsedDoc(self.name, self.text, self.pages, 1.0, api_cost_usd=self.cost,
                         compute_cost_usd=0.001)


@pytest.fixture
def pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(config.Settings, "cache_dir", property(lambda s: tmp_path / "cache"))
    p = tmp_path / "c.pdf"
    p.write_bytes(b"%PDF fake")
    return p


def parsers(pypdf, multimodal=CONTRACT):
    return {"pypdf": Fake("pypdf", pypdf, 10 if pypdf is SCAN else 1),
            "multimodal": Fake("multimodal", multimodal, cost=0.02)}


def test_page_markers_and_whitespace_do_not_count_as_text():
    scan = ParsedDoc("pypdf", SCAN, 10, 0.0)
    assert len(SCAN) > 5 * 10  # enough to pass a naive length check
    assert chars_per_page(scan) == 0 and not is_readable(scan)
    assert is_readable(ParsedDoc("pypdf", CONTRACT, 1, 0.0))


def test_threshold_is_per_page():
    assert is_readable(ParsedDoc("p", "x" * 1000, 10, 0.0))
    assert not is_readable(ParsedDoc("p", "x" * 999, 10, 0.0))


def test_auto_keeps_the_free_parser_when_text_is_good(pdf):
    ps = parsers(CONTRACT)
    doc = parse_document("auto", pdf, ps.__getitem__)
    assert doc.parser == "pypdf" and ps["multimodal"].calls == 0


def test_auto_sends_scans_to_multimodal_and_charges_both(pdf):
    ps = parsers(SCAN)
    for _ in range(2):  # the second pass comes from the cache and must not add costs again
        doc = parse_document("auto", pdf, ps.__getitem__)
        assert doc.parser == "multimodal" and doc.text == CONTRACT
        assert doc.total_cost_usd == pytest.approx(0.022) and doc.latency_s == 2.0
        assert "0 characters per page" in doc.meta["fallback_reason"]
    assert ps["multimodal"].calls == 1


def test_auto_falls_back_when_pypdf_crashes(pdf):
    doc = parse_document("auto", pdf, parsers(RuntimeError("bad xref")).__getitem__)
    assert doc.parser == "multimodal" and doc.meta["fallback_reason"] == "bad xref"


def test_unreadable_even_after_fallback_raises(pdf):
    with pytest.raises(UnreadableDocument, match="multimodal found 0"):
        parse_document("auto", pdf, parsers(SCAN, multimodal="[page 1]\n").__getitem__)


def test_budget_stop_is_not_disguised(pdf):
    with pytest.raises(BudgetExceeded):
        parse_document("auto", pdf, parsers(SCAN, multimodal=BudgetExceeded("cap")).__getitem__)


def test_named_parser_is_never_swapped(pdf):
    ps = parsers(SCAN)
    with pytest.raises(UnreadableDocument):
        parse_document("pypdf", pdf, ps.__getitem__)
    assert parse_document("pypdf", pdf, ps.__getitem__, gate=False).text == SCAN
    assert ps["multimodal"].calls == 0


@pytest.fixture
def grid(pdf, doc, monkeypatch):
    """run_grid on one scanned document, with parsers and the LLM faked."""
    ps, sent = parsers(SCAN), []

    def fake_llm(text, model, **meta):
        sent.append(text)
        return ExtractionResult(record={f.key: empty_field(f) for f in FIELDS},
                                status="valid_first_pass", attempts=1, response_mode="json_schema")

    monkeypatch.setattr(pipeline, "setup_tracing", lambda: None)
    monkeypatch.setattr(pipeline, "load_documents", lambda: {"toy": doc})
    monkeypatch.setattr(pipeline, "source_path", lambda d, v: pdf)
    monkeypatch.setattr(pipeline, "get_parser", ps.__getitem__)
    monkeypatch.setattr(pipeline, "process_text", fake_llm)
    store = Store(":memory:")

    def go(parser, **kw):
        stats = run_grid([Job("toy", "scanned", parser, "m")], store, workers=1, **kw)
        return stats, store.df("SELECT * FROM runs ORDER BY created_at DESC").iloc[0], sent
    return go


def test_batch_auto_reroutes_scan(grid):
    stats, row, sent = grid("auto")
    assert stats["ok"] == 1 and stats["sent_to_multimodal"] == 1
    assert sent == [CONTRACT]
    assert (row.parser, row.parser_used) == ("auto", "multimodal")


def test_batch_named_parser_records_error_not_empty_record(grid):
    stats, row, sent = grid("pypdf")
    assert stats["error"] == 1 and sent == []  # no LLM spend
    assert "characters per page" in row.error and row.record is None


def test_batch_no_gate_keeps_raw_benchmark_behaviour(grid):
    stats, row, sent = grid("pypdf", gate=False)
    assert stats["ok"] == 1 and sent == [SCAN] and row.parser_used == "pypdf"


def test_store_upgrades_databases_without_parser_used(tmp_path):
    path = tmp_path / "old.duckdb"
    s = Store(path)
    s.con.execute("DROP VIEW v_config_summary; DROP VIEW v_field_prf; DROP VIEW v_scores; DROP VIEW v_runs")
    s.con.execute("ALTER TABLE runs DROP COLUMN parser_used")
    s.close()
    s = Store(path)
    s.write_run(doc_id="d", variant="api", parser="auto", model="m", prompt_version=PROMPT_VERSION,
                parsed=ParsedDoc("multimodal", "x", 1, 0.1), error=json.dumps("e"))
    assert s.df("SELECT parser_used FROM runs").parser_used[0] == "multimodal"
