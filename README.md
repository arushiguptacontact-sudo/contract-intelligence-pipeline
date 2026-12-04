# Contract Intelligence Pipeline

**Turns commercial contract PDFs into validated, auditable JSON records, and measures how
accurate those records are field by field against lawyer-labelled ground truth.**

> **Status, 5 Dec 2026: interim.** The pipeline, evaluation harness, API and deployment config are
> complete and tested. The full benchmark stopped early because the OpenRouter account ran out of
> credits. The results below come from the runs that finished, and the sample size is shown next to
> each number. Once credits are topped up, the remaining jobs resume from the cache:
> `make grid && make report`.

---

## 1. Executive summary

**The problem.** Contract review is one of the highest-volume document workflows in any company:
procurement, sales, legal ops and M&A diligence all depend on it. Analysts read contracts to answer
the same ~40 questions. Who are the parties? When does it expire? Does it auto-renew? Is liability
capped? Can it be assigned? This project automates that read-out and, just as important,
**measures how much of the output can be trusted**.

**What was built.**
- A production-shaped pipeline: parse → extract → validate → score → store → serve.
- It supports four interchangeable parsers and any LLM available on OpenRouter.
- Every answer comes with verbatim supporting quotes, and those quotes are automatically checked
  against the source document.

**Key findings so far.**

| # | Finding | Evidence |
|---|---|---|
| 1 | **The cheapest model matched the most expensive one on quality, at about 10% of the cost.** DeepSeek v4.1 Flash scored macro-F1 0.720 for $0.008 per contract. Claude Sonnet 5.5 scored 0.714 for $0.088. | Same 19 test contracts, same parser (§4.1) |
| 2 | **Accuracy depends on what kind of field is extracted.** Jurisdiction and party names are close to solved (F1 0.95–0.97). Yes/no clause detection is the weakest group (F1 0.83), and it fails mostly by **over-flagging**: precision 0.78 against recall 0.88. | 36 test contracts (§4.2) |
| 3 | **Weak spots are specific and fixable.** Volume Restriction (F1 0.22) and Competitive Restriction Exception (precision 0.47) are confused with neighbouring concepts. Expiration Date (recall 0.59) fails when the end date has to be *computed* from a term length. | §4.3 |
| 4 | **The validation layer catches real failures.** 100% of test outputs are schema-valid: 90% on the first pass, the rest after automated repair, and no record lost a field. Only 0.24% of quoted excerpts could not be found in the source. | 89 test runs (§5) |
| 5 | **Not every vendor supports guaranteed-schema output.** Through OpenRouter, Claude Sonnet 5.5 had no provider that accepts strict JSON-schema mode. The pipeline detected this and fell back automatically on every call. | §5 |
| 6 | **The public benchmark is cleaner than real company intake.** 507 of CUAD's 510 PDFs are digitally generated, so parser choice hardly matters on them. To test the realistic case, the pipeline creates degraded "scanned" copies. | §3 |

**Recommendation (interim).** Use the low-cost model as the default extractor for born-digital
contracts. Send the known-weak fields (§4.3) and anything flagged by validation to human review.
Do not choose a premium model on reputation: on this task it did not earn its 10× price.
Revisit this once the full benchmark, including scanned documents, finishes.

---

## 2. How it works

```mermaid
flowchart LR
    A[Contract PDF] --> B{Parser}
    B -->|born-digital| B1[pypdf<br/>text layer, free]
    B -->|layout / OCR| B2[Docling<br/>local, no API cost]
    B -->|hosted| B3[LlamaParse<br/>per-page fee]
    B -->|vision LLM| B4[Multimodal<br/>page images to text]
    B1 & B2 & B3 & B4 --> C[LLM extraction<br/>OpenRouter, strict JSON schema<br/>41 fields + verbatim quotes]
    C --> D[Validation<br/>semantic rules, repair loop,<br/>field salvage, grounding check]
    D --> E[(DuckDB<br/>runs, scores,<br/>validation events)]
    D --> F[FastAPI<br/>POST /extract]
    E --> G[Evaluation report<br/>P / R / F1 per field]
    C -.traces.-> H[Arize]
```

| Stage | What happens | Why it matters |
|---|---|---|
| **Parse** | The PDF becomes text through one of four parsers behind a common interface. Results are cached by file hash. | Lets cost and quality be compared like for like. |
| **Extract** | One LLM call returns all 41 fields in a fixed JSON schema. Every answer includes verbatim quotes. | Structured output that a database can ingest, and evidence a reviewer can check. |
| **Validate** | Business rules the schema can't express are enforced. Failures are sent back to the model to fix. Unfixable fields are blanked and flagged, not dropped. | Bad output never silently reaches downstream systems. |
| **Score** | Each field is compared with CUAD's lawyer labels. | Quality is a measured number, not an impression. |
| **Store / serve** | Everything is written to DuckDB. A FastAPI service exposes extraction and metrics. | Results can be audited, queried and deployed. |

---

## 3. Data: what was chosen and why

**Dataset:** [CUAD v1](https://www.atticusprojectai.org/cuad) is 510 real commercial contracts from
SEC EDGAR filings. Each one has been annotated by legal experts for 41 categories: about 13,000
labels, covering 25 contract types (licence, supply, distribution, franchise and others).

**Why CUAD:** it comes with expert ground truth, so accuracy can be measured from day one. The
contracts are real-world, long (median 11 pages, up to 154) and varied.

**Selection (60 contracts, stratified, not random):**

| Dimension | How it was used |
|---|---|
| Contract type | All 25 CUAD contract families are represented. |
| Length | 18 short (<10 pages), 25 medium (10–30), 17 long (>30). |
| Text-layer quality | Every one of the 510 PDFs was profiled. Weak or mixed text layers were over-sampled to about 40% of the selection. |
| Split | **50 test / 10 dev.** Prompts were tuned only on dev. Every number in this README is from **test**. |

**Finding: the benchmark is too clean.** Profiling showed a median of 2,750 characters of
embedded text per page; only 3 of 510 PDFs have a weak text layer. Real company intake
(faxes, photocopies, phone scans) looks nothing like that. To test the case that matters, the
pipeline makes a **synthetic scanned copy** of 18 contracts: rasterised at 150 dpi, skewed ±1.2°,
blurred, speckled, JPEG-compressed, with the text layer removed (`data/degrade.py`). The labels stay
the same, so any drop in accuracy on these copies is caused by parsing alone.

---

## 4. Results (interim)

### 4.1 Model comparison: quality vs cost

All three models were run on the **same 19 test contracts**, with the same parser (pypdf) and the
same prompt.

| Model | Tier | Macro-F1 | Precision | Recall | Cost / contract | Latency | Valid on 1st pass |
|---|---|---|---|---|---|---|---|
| DeepSeek v4.1 Flash | budget | **0.720** | 0.837 | 0.883 | **$0.008** | 54 s | 79% |
| Claude Sonnet 5.5 | premium | 0.714 | **0.866** | 0.883 | $0.088 | **16 s** | 89% |
| Gemini 3.7 Flash | mid | 0.691 | 0.831 | 0.880 | $0.031 | 31 s | **100%** |

How to read this:
- **Quality is a statistical tie.** On 19 contracts, a 0.03 difference in macro-F1 is within noise.
- **Cost is not a tie.** The premium model costs 10× more. At 100,000 contracts a year that is
  roughly **$800 vs $8,800** in model spend.
- **The premium model buys speed and precision.** It is 3× faster and makes fewer false flags.
  That matters for interactive use, not for batch processing.
- Macro-F1 (the mean over fields) is lower than micro precision and recall because rare fields with
  few examples pull the average down. That is intentional, so weak fields can't hide.

### 4.2 Accuracy by field type

Budget model, **36 test contracts**.

| Field type | Example fields | F1 | Precision | Recall | Read-out |
|---|---|---|---|---|---|
| Jurisdiction | Governing law | **0.97** | 1.00 | 0.93 | Production-ready |
| Entity | Document name, parties | **0.95** | 0.96 | 0.95 | Production-ready |
| Duration | Renewal term, notice period | 0.87 | 0.83 | 0.91 | Good; spot-check |
| Date | Agreement, effective and expiration dates | 0.83 | 0.88 | 0.78 | Misses computed dates |
| Clause (yes/no) | 33 legal provisions | 0.83 | 0.78 | 0.88 | Over-flags; needs review |

### 4.3 Where the model is strong and where it is weak

Budget model, 36 test contracts. Only fields with at least 5 positive examples are shown.

| Strongest fields | F1 | | Weakest fields | F1 | Failure mode |
|---|---|---|---|---|---|
| Anti-Assignment (n=28) | 1.00 | | Volume Restriction (n=5) | 0.22 | Confused with minimum-purchase commitments |
| Document Name (n=36) | 1.00 | | Uncapped Liability (n=6) | 0.63 | Over-flagged (precision 0.50); confused with a liability *cap* |
| ROFR / ROFO / ROFN (n=6) | 1.00 | | Expiration Date (n=32) | 0.64 | Recall 0.59: fails when the end date must be computed from a term |
| No-Solicit of Employees (n=7) | 1.00 | | Competitive Restriction Exception (n=8) | 0.64 | Over-flagged (precision 0.47) |
| Governing Law (n=30) | 0.97 | | Non-Compete (n=13) | 0.72 | Mixed errors |

**What this means operationally:** route these five weak fields to a human reviewer, or add a
targeted second pass for them. Accept the strong fields automatically.

### 4.4 Parser comparison (pending)

The parser comparison covers pypdf, Docling, LlamaParse and multimodal, on original vs scanned
copies. It is queued but did not start before credits ran out. All four parsers are implemented and
smoke-tested. On a synthetic scan, pypdf recovers **0 characters** and Docling OCR recovers the full
page. This experiment answers the OCR-vs-multimodal cost/quality question, and its results will
appear in [REPORT.md](REPORT.md).

### 4.5 Effect of prompt tuning

On the dev split only: adding explicit annotation conventions for the six most-confused categories
raised micro-F1 from **0.851 to 0.884** (recall 0.86 → 0.90) and removed all partial records.
Every run stores a `PROMPT_VERSION`, so before/after comparisons stay reproducible.

---

## 5. Data quality and schema validation

LLM output is untrusted input, so it passes through five layers before anything is stored:

| Layer | Check | On failure | Observed (89 test runs) |
|---|---|---|---|
| 1. Structured output | The provider enforces the JSON schema (strict mode). | Fall back to JSON mode with the schema in the prompt. | Fallback needed on 100% of Claude calls (no provider supports strict mode for that model) |
| 2. Semantic rules | Real ISO dates; "present" requires a quote; "absent" forbids one; value and unit agree; at least 2 parties. | Errors are sent back to the model. | Caught on 10% of runs |
| 3. Repair loop | Up to 2 correction rounds. Truncated output is not replayed; the task is restated with tighter limits. | Move to salvage. | **All** caught errors repaired |
| 4. Field salvage | Each field is validated on its own. | That field is blanked and flagged; the other 40 are kept. | 0 records needed salvage |
| 5. Grounding | Every "verbatim" quote is fuzzy-searched in the source. | Quote is flagged as ungrounded. | **0.24%** of quotes ungrounded |

Every validation event is logged with its run, attempt, stage and field in the
`validation_events` table. That gives a full audit trail of what was corrected and why.

---

## 6. How accuracy is measured

- **Unit of measurement:** one field in one contract. Results roll up into per-field precision,
  recall and F1, then into field type, model, parser and document type.
- **Counting:** standard information-extraction rules.
  - TP: the value is correct.
  - FP: a value was given but it is wrong, or the field doesn't exist.
  - FN: the field exists but was missed or wrong.
  - A wrong answer therefore counts **against both precision and recall**.
- **Matching rules by type:**

| Type | Rule |
|---|---|
| Clause | Present / absent vs the lawyer label |
| Date | Compared only on the parts the annotator could determine (e.g. year-only labels) |
| Duration | Converted to days with ±4% tolerance ("12 months" = "1 year") |
| Jurisdiction | Normalised name containment ("State of New York" = "New York") |
| Parties | One-to-one fuzzy matching, scored per party |
| Evidence | Quote overlaps a labelled span (token Jaccard ≥ 0.5, the CUAD paper's threshold) |

- **Sanity check on the scorer:** feeding the lawyer labels in as predictions scores
  **macro-F1 0.998** over all 510 contracts. The remaining 0.2% is noise in the labels themselves
  (e.g. dates annotated as `[]/[]/[]`).
- **Leakage control:** prompts are tuned on dev only. Test results are never used for tuning.

---

## 7. Cost model and controls

| Component | Unit cost (measured) | Notes |
|---|---|---|
| Extraction, budget model | $0.008 / contract | Real spend reported by OpenRouter (`usage.cost`), not estimated |
| Extraction, premium model | $0.088 / contract | |
| pypdf parsing | ≈ $0 | Milliseconds |
| Docling parsing | compute only | Charged at estimated Cloud Run CPU rates so it sits on the same $ axis |
| LlamaParse | per page | Configurable (`LLAMAPARSE_USD_PER_PAGE`) |
| **Benchmark spend to date** | **≈ $3.50** | Dev tuning plus 99 test runs |

Controls:
- **Hard spend cap per run.** `CIQ_MAX_SPEND_USD` stops the run before the budget is exceeded.
- **Result caching.** Nothing is re-billed: results are keyed by document, parser, model and prompt
  version.
- **Retries limited to transient errors.** Only rate limits and 5xx responses are retried.

---

## 8. Risks, limitations and governance

| Area | Position |
|---|---|
| **Sample size** | Interim model comparison uses n=19 contracts with no confidence intervals. Treat differences under ~0.05 F1 as ties. The full run (n=50) and bootstrap intervals are next. |
| **Synthetic scans** | Simulated degradation is a stand-in for real scans, not a replacement. Validate on a sample of real intake before production. |
| **Label noise** | CUAD labels are expert-made but imperfect. The scorer's own ceiling is 0.998. |
| **Data privacy** | Through OpenRouter, contract text is sent to third-party model providers. For confidential material: use providers with zero data retention (OpenRouter supports this per request), or keep parsing local (Docling) and use a self-hosted model. |
| **Human in the loop** | The system *assists* review. Weak fields (§4.3) and any flagged record should go to a reviewer. Quotes are provided so verification takes seconds. |
| **Non-determinism** | Temperature is 0, but provider-side variation still exists. Benchmarks record model, provider routing and prompt version for reproducibility. |
| **Observability** | Every LLM call is traced to Arize with prompt, output, tokens, cost and document metadata, so failures can be sliced by model, parser and document. |

---

## 9. Running it

```bash
make setup          # Python venv + dependencies
cp .env.example .env    # add OPENROUTER_API_KEY (LlamaParse and Arize keys optional)
make data           # download CUAD, profile 510 PDFs, select 60, create scanned copies
make dev            # tune on 10 dev contracts (~$0.10)
make grid           # full benchmark (resumes; capped spend)
make report         # writes REPORT.md + charts
make test           # 31 automated tests, no network or spend
```

**API:**

```bash
make api
curl -F file=@contract.pdf "localhost:8080/extract?parser=pypdf"
```

| Endpoint | Returns |
|---|---|
| `POST /extract?parser=&model=` | The structured record, cost, validation status, repair events and ungrounded fields |
| `GET /documents/{run_id}` | A stored run, for audit |
| `GET /metrics` | Benchmark accuracy per configuration and field type |
| `GET /healthz` | Liveness and prompt version |

**Deploy to Google Cloud Run:** `make deploy PROJECT=<gcp-project>`.
- The container is slim; the 2 GB local OCR engine is opt-in.
- It runs private by default.
- API keys come from Secret Manager.
- A snapshot of the benchmark results is baked into the image for `/metrics`.

---

## 10. Repository map

| Path | Purpose |
|---|---|
| `src/contractiq/data/` | CUAD download and label loading; stratified selection; synthetic scans |
| `src/contractiq/parsing/` | pypdf, Docling, LlamaParse and multimodal parsers, with cache |
| `src/contractiq/schema/contract.py` | The 41-field output schema and business-rule validators |
| `src/contractiq/extraction/` | OpenRouter client (cost capture, retries, spend cap) and the validation strategy |
| `src/contractiq/eval/` | Normalisation, scoring, gold-label sanity check |
| `src/contractiq/store/db.py` | DuckDB tables and analytics views |
| `src/contractiq/api/main.py` | FastAPI service |
| `src/contractiq/report.py` | Generates REPORT.md and charts |
| `scripts/run_grid.sh` | The exact benchmark that was run |
| `tests/` | Schema, scoring, normalisation and API tests |

---

## 11. Next steps

1. **Finish the benchmark:** model comparison on all 50 test contracts, and the parser comparison
   on clean vs scanned copies. Add bootstrap confidence intervals.
2. **Targeted second pass** on the five weak fields: a narrower prompt per field, rerun only where
   the first pass flagged the field.
3. **Confidence-based routing:** auto-accept grounded, high-precision fields; queue the rest for
   review; measure reviewer time saved.
4. **Validate on real scanned intake**, a sample from an actual contract repository.
