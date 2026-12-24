"""DuckDB analytics store. One file, queryable with plain SQL for the report."""
from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from contractiq.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id VARCHAR PRIMARY KEY, contract_type VARCHAR, pages INTEGER,
    chars_per_page DOUBLE, messiness VARCHAR, length_bucket VARCHAR, split VARCHAR,
    has_scanned_variant BOOLEAN
);
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY, created_at TIMESTAMP, doc_id VARCHAR, variant VARCHAR,
    parser VARCHAR, model VARCHAR,
    parse_pages INTEGER, parse_chars INTEGER, parse_latency_s DOUBLE,
    parse_api_cost_usd DOUBLE, parse_compute_cost_usd DOUBLE,
    extract_cost_usd DOUBLE, extract_latency_s DOUBLE, prompt_tokens INTEGER,
    completion_tokens INTEGER, attempts INTEGER, status VARCHAR, response_mode VARCHAR,
    n_chunks INTEGER, error VARCHAR, record JSON
);
ALTER TABLE runs ADD COLUMN IF NOT EXISTS prompt_version INTEGER DEFAULT 1;
-- Differs from `parser` when parser = 'auto' (the quality gate picks the real one).
ALTER TABLE runs ADD COLUMN IF NOT EXISTS parser_used VARCHAR;
-- Second pass over the weak fields, linked to the first-pass run it refines. Kept apart from
-- `runs` so first-pass benchmark numbers never mix with refined ones.
CREATE TABLE IF NOT EXISTS second_pass (
    base_run_id VARCHAR, version INTEGER, model VARCHAR, created_at TIMESTAMP, status VARCHAR,
    attempts INTEGER, cost_usd DOUBLE, latency_s DOUBLE, prompt_tokens INTEGER,
    completion_tokens INTEGER, fields JSON, reasoning JSON, error VARCHAR
);
-- A person's verdict on one extracted field of an uploaded document.
CREATE TABLE IF NOT EXISTS reviews (
    run_id VARCHAR, field VARCHAR, correct BOOLEAN, created_at TIMESTAMP, PRIMARY KEY (run_id, field)
);
CREATE TABLE IF NOT EXISTS validation_events (
    run_id VARCHAR, attempt INTEGER, stage VARCHAR, field VARCHAR, message VARCHAR
);
CREATE TABLE IF NOT EXISTS scores (
    run_id VARCHAR, doc_id VARCHAR, field VARCHAR, field_type VARCHAR,
    gold_present BOOLEAN, pred_present BOOLEAN, tp INTEGER, fp INTEGER, fn INTEGER,
    ev_pred INTEGER, ev_pred_hit INTEGER, ev_gold INTEGER, ev_gold_hit INTEGER,
    ungrounded INTEGER
);

CREATE OR REPLACE VIEW v_runs AS
SELECT r.*, d.contract_type, d.messiness, d.length_bucket, d.split,
       r.parse_api_cost_usd + r.parse_compute_cost_usd + r.extract_cost_usd AS total_cost_usd
FROM runs r LEFT JOIN documents d USING (doc_id)
WHERE r.error IS NULL AND r.prompt_version = (SELECT max(prompt_version) FROM runs);

CREATE OR REPLACE VIEW v_scores AS
SELECT s.*, r.parser, r.model, r.variant, r.status, d.contract_type, d.messiness, d.split
FROM scores s JOIN runs r USING (run_id) LEFT JOIN documents d ON d.doc_id = s.doc_id
WHERE r.prompt_version = (SELECT max(prompt_version) FROM runs);

-- Per (parser, model, variant, field) precision / recall / F1.
CREATE OR REPLACE VIEW v_field_prf AS
SELECT parser, model, variant, field, field_type,
       sum(tp) tp, sum(fp) fp, sum(fn) fn, sum(gold_present::INT) support,
       sum(tp) / nullif(sum(tp) + sum(fp), 0) AS precision,
       sum(tp) / nullif(sum(tp) + sum(fn), 0) AS recall,
       2 * sum(tp) / nullif(2 * sum(tp) + sum(fp) + sum(fn), 0) AS f1,
       sum(ev_pred_hit) / nullif(sum(ev_pred), 0) AS evidence_precision,
       sum(ev_gold_hit) / nullif(sum(ev_gold), 0) AS evidence_recall,
       sum(ungrounded) / nullif(sum(ev_pred), 0) AS ungrounded_rate
FROM v_scores GROUP BY ALL;

-- Headline: quality vs cost per configuration.
CREATE OR REPLACE VIEW v_config_summary AS
WITH f AS (
    SELECT parser, model, variant, avg(f1) AS macro_f1,
           sum(tp) / nullif(sum(tp) + sum(fp), 0) AS micro_precision,
           sum(tp) / nullif(sum(tp) + sum(fn), 0) AS micro_recall
    FROM v_field_prf GROUP BY ALL
), c AS (
    SELECT parser, model, variant, count(*) AS n_docs,
           avg(total_cost_usd) AS cost_per_doc, avg(parse_api_cost_usd + parse_compute_cost_usd) AS parse_cost_per_doc,
           avg(extract_cost_usd) AS extract_cost_per_doc,
           avg(parse_latency_s + extract_latency_s) AS latency_per_doc,
           avg((status = 'valid_first_pass')::INT) AS first_pass_valid_rate,
           avg((status = 'repaired')::INT) AS repaired_rate,
           avg((status = 'partial')::INT) AS partial_rate
    FROM v_runs GROUP BY ALL
)
SELECT * FROM f JOIN c USING (parser, model, variant) ORDER BY variant, macro_f1 DESC;
"""

_lock = threading.Lock()


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or get_settings().db_path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True) if self.path != ":memory:" else None
        self.con = duckdb.connect(self.path)
        self.con.execute(SCHEMA)

    # -- writes ---------------------------------------------------------------
    def upsert_documents(self, df: pd.DataFrame) -> None:
        cols = ["doc_id", "contract_type", "pages", "chars_per_page", "messiness",
                "length_bucket", "split", "has_scanned_variant"]
        with _lock:
            self.con.register("_docs", df[cols])
            self.con.execute("INSERT OR REPLACE INTO documents SELECT * FROM _docs")
            self.con.unregister("_docs")

    def has_run(self, doc_id: str, variant: str, parser: str, model: str,
                prompt_version: int) -> bool:
        with _lock:
            return bool(self.con.execute(
                "SELECT 1 FROM runs WHERE doc_id=? AND variant=? AND parser=? AND model=? "
                "AND prompt_version=? AND error IS NULL LIMIT 1",
                [doc_id, variant, parser, model, prompt_version]).fetchone())

    def write_run(self, *, doc_id, variant, parser, model, parsed=None, result=None,
                  scores=None, ungrounded=None, error: str | None = None,
                  prompt_version: int = 0) -> str:
        run_id = uuid.uuid4().hex[:12]
        row = [run_id, datetime.now(timezone.utc), doc_id, variant, parser, model,
               getattr(parsed, "pages", None), len(parsed.text) if parsed else None,
               getattr(parsed, "latency_s", None), getattr(parsed, "api_cost_usd", None),
               getattr(parsed, "compute_cost_usd", None),
               getattr(result, "cost_usd", None), getattr(result, "latency_s", None),
               getattr(result, "prompt_tokens", None), getattr(result, "completion_tokens", None),
               getattr(result, "attempts", None), getattr(result, "status", None),
               getattr(result, "response_mode", None), getattr(result, "n_chunks", None),
               error, json.dumps(result.record) if result else None, prompt_version,
               getattr(parsed, "parser", None)]
        with _lock:
            self.con.execute(f"INSERT INTO runs VALUES ({','.join('?' * len(row))})", row)
            if result is not None:
                ev = [[run_id, e.attempt, e.stage, e.field, e.message] for e in result.events]
                if ev:
                    self.con.executemany("INSERT INTO validation_events VALUES (?,?,?,?,?)", ev)
            if scores:
                ug = ungrounded or {}
                rows = [[run_id, *asdict(s).values(), ug.get(s.field, 0)] for s in scores]
                self.con.executemany(
                    f"INSERT INTO scores VALUES ({','.join('?' * len(rows[0]))})", rows)
        return run_id

    def write_review(self, run_id: str, field: str, correct: bool | None) -> None:
        with _lock:
            if correct is None:
                self.con.execute("DELETE FROM reviews WHERE run_id = ? AND field = ?", [run_id, field])
            else:
                self.con.execute("INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?)",
                                 [run_id, field, correct, datetime.now(timezone.utc)])

    def write_second_pass(self, base_run_id: str, version: int, model: str, result=None,
                          error: str | None = None) -> None:
        r = result
        row = [base_run_id, version, model, datetime.now(timezone.utc), getattr(r, "status", None),
               getattr(r, "attempts", None), getattr(r, "cost_usd", None),
               getattr(r, "latency_s", None), getattr(r, "prompt_tokens", None),
               getattr(r, "completion_tokens", None), json.dumps(r.fields) if r else None,
               json.dumps(r.reasoning) if r else None, error]
        with _lock:
            self.con.execute(f"INSERT INTO second_pass VALUES ({','.join('?' * len(row))})", row)

    # -- reads ----------------------------------------------------------------
    def df(self, sql: str, params: list | None = None) -> pd.DataFrame:
        with _lock:
            return self.con.execute(sql, params or []).df()

    def close(self) -> None:
        self.con.close()
