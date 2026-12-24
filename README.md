# Contract Intelligence Pipeline

[![tests](https://github.com/arushiguptacontact-sudo/contract-intelligence-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/arushiguptacontact-sudo/contract-intelligence-pipeline/actions/workflows/tests.yml)

**Turns commercial contract PDFs into validated, auditable JSON records, and measures how
accurate those records are field by field against lawyer-labelled ground truth.**

Benchmark: 324 test runs across 3 LLMs, 4 parsers, and clean vs scanned copies of 50 held-out
contracts. Every accuracy figure comes with a 95% confidence interval.
Full results: **[REPORT.md](REPORT.md)**.

![Test page: a scanned contract on the left, the extracted record with highlighted quotes on the right](reports/ui_result.png)

*A simulated scan of a public contract from the test set, uploaded to the test page. The file has no text
layer, so the pages were read as images. Result: a validated 41-field record in 34 seconds for
$0.016, each found answer backed by a quote.*

---

## 1. Executive summary

**The problem.** Contract review is one of the highest-volume document workflows in any company.
Procurement, sales, legal ops and M&A diligence all rely on it. Analysts read contracts to answer
the same ~40 questions. Who are the parties? When does it expire? Does it auto-renew? Is liability
capped? Can it be assigned? This project automates that read-out and, just as importantly,
**measures how far the output can be trusted.**

**What was built.**
- A production-shaped pipeline: parse → extract → validate → score → store → serve.
- Four interchangeable parsers and any LLM available on OpenRouter.
- Every answer comes with verbatim supporting quotes, and each quote is automatically checked
  against the source document.

### Key findings

| # | Finding | Evidence |
|---|---|---|
| 1 | **Paying 12× more for a premium model bought no accuracy.** DeepSeek v4.1 Flash, Gemini 3.7 Flash and Claude Sonnet 5.5 are statistically tied (macro-F1 0.781–0.788). Cost per contract is $0.009, $0.035 and $0.103 respectively. | 49 contracts. Sonnet − DeepSeek = −0.001 (95% CI −0.027 to +0.031) |
| 2 | **On born-digital PDFs, the free parser is as good as the paid ones.** pypdf, Docling and LlamaParse score 0.783–0.785. LlamaParse adds $0.096 per contract for no gain. | 50 contracts. LlamaParse − pypdf = +0.000 (CI −0.013 to +0.015) |
| 3 | **On scans, parser choice decides everything.** pypdf drops to **F1 0.000**. Multimodal (a vision LLM reading page images) keeps almost all its accuracy: 0.797 vs 0.806 clean, at $0.022 per contract. LlamaParse is similar (0.782) at about 3× the cost. Docling (local OCR) loses the most (0.742) and is the slowest (97 s per contract), but it never sends data off the machine. | 15 contracts, clean vs synthetic scan |
| 4 | **A valid schema doesn't mean a correct record.** On scanned PDFs, pypdf extracts no text. The model correctly returns an all-empty record, and **93% of those records pass validation**. Without a parse-quality gate, a failed parse looks like a clean contract with no clauses. | §4.3 |
| 5 | **Accuracy depends heavily on the type of field.** Jurisdiction (0.96) and party/title entities (0.94) are close to solved. Dates (0.83–0.88) are good. Yes/no clause detection is the weakest group (0.81–0.83), and its errors are mostly **false positives**. | 49 contracts, all 3 models |
| 6 | **Eight fields need human review.** Volume Restriction, No-Solicit of Customers, Competitive Restriction Exception, IP Ownership Assignment, Uncapped Liability, Expiration Date, Post-Termination Services and Non-Compete all score F1 below 0.76 after one pass. | §4.4 |
| 7 | **The validation layer catches every failure it was designed for.** 86% of outputs are valid on the first pass and 14% are repaired automatically. No record lost a field, and only **0.48%** of 6,230 quoted excerpts couldn't be found in the source. | 324 test runs (§5) |
| 8 | **Strict schema mode isn't available for every model.** Through OpenRouter, no provider supports strict JSON-schema output for Claude Sonnet 5.5. The pipeline detected this on all 49 Claude runs and fell back to JSON mode automatically, with no loss of accuracy. | §5 |
| 9 | **A targeted second pass lifts the eight weak fields from F1 0.648 to 0.740.** Re-reading only those fields, with full definitions and reasoning before each answer, costs about $0.004 more per contract. Expiration Date did not improve. | 80 holdout contracts, never used for tuning: +0.092 (CI +0.041 to +0.151). §4.6 |

### Recommendation

1. **Route documents by text-layer quality.**
   - Born-digital PDFs go to **pypdf**, which is free and takes about a second.
   - Scans go to the **multimodal parser** (about $0.013 per contract to parse).
   - Where contracts must not leave your own infrastructure, use **Docling** for scans instead,
     and accept roughly 5 points less F1.
2. **Use the low-cost extraction model** (DeepSeek v4.1 Flash) by default. At 100,000 contracts a
   year that is about **$900 instead of $10,300** in model spend, with the same measured accuracy. Keep the **second
   pass** on: it adds roughly $400–800 at that volume.
3. **Accept the strong fields automatically.** Send the eight weak fields, and any record flagged
   by validation or grounding, to a reviewer. Each answer carries its supporting quote, so
   checking one takes seconds.
4. **Gate on parse quality**, not only on schema validity (finding 4). This is built in for batch
   runs, the command line and the API: a file with no usable text goes to the multimodal parser,
   and if that also finds nothing it is reported as an error, never as an empty record.

---

## 2. How it works

```mermaid
flowchart LR
    A[Contract PDF] --> B{Parser}
    B -->|default| B1[pypdf<br/>text layer, free]
    B -->|layout / OCR| B2[Docling<br/>local, no API cost]
    B -->|hosted| B3[LlamaParse v2<br/>per-page credits]
    B -->|vision LLM| B4[Multimodal<br/>page images to text]
    B1 & B2 & B3 & B4 --> Q{Quality gate<br/>100+ characters<br/>per page?}
    Q -->|no: retry scans| B4
    Q -->|still no| X[Error, not an<br/>empty record]
    Q -->|yes| C[LLM extraction<br/>OpenRouter, strict JSON schema<br/>41 fields + verbatim quotes]
    C --> S[Second pass<br/>8 weak fields,<br/>full definitions]
    S --> D[Validation<br/>semantic rules, repair loop,<br/>field salvage, grounding check]
    D --> E[(DuckDB<br/>runs, scores,<br/>validation events)]
    D --> F[FastAPI<br/>POST /extract]
    E --> G[Evaluation report<br/>P / R / F1 + bootstrap CIs]
    C -.traces.-> H[Arize]
```

| Stage | What happens | Why it matters |
|---|---|---|
| **Parse** | The PDF becomes text through one of four parsers behind a common interface. Results are cached by file hash. | Cost and quality can be compared like for like. |
| **Quality gate** | Counts characters of real text per page. Below 100, the file is treated as a scan and re-read by the multimodal parser. | A failed parse can't pass as a contract with no clauses. |
| **Extract** | One LLM call returns all 41 fields in a fixed JSON schema, with verbatim quotes for every answer. | Structured output ready for a database, plus evidence a reviewer can check. |
| **Second pass** | Re-reads the contract for the eight weakest fields only, with full definitions, and explains each answer. On by default in the API, the test page and `contractiq extract`; a separate command for batches. | Fixes the fields the first pass gets wrong most often. |
| **Validate** | Enforces business rules the schema can't express. Failures go back to the model to fix. Fields that can't be fixed are blanked and flagged rather than dropped. | Bad output never silently reaches downstream systems. |
| **Score** | Each field is compared with CUAD's lawyer labels. Confidence intervals come from a document-level bootstrap. | Quality is a measured number with error bars, not an impression. |
| **Store / serve** | Everything is written to DuckDB. A FastAPI service exposes extraction and metrics. | Results can be audited, queried and deployed. |

---

## 3. Data: what was chosen and why

**Dataset:** [CUAD v1](https://www.atticusprojectai.org/cuad). It contains 510 real commercial
contracts from SEC EDGAR filings, annotated by legal experts for 41 categories (about 13,000
labels) across 25 contract types.

**Why CUAD:** it comes with expert ground truth, so accuracy can be measured from day one. The
contracts are real, long (median 11 pages, up to 154) and varied.

**Selection.** 60 contracts were chosen by stratified sampling, not at random:

| Dimension | How it was used |
|---|---|
| Contract type | All 25 CUAD contract families are represented. |
| Length | Test split: 15 short (under 10 pages), 22 medium (10–30), 13 long (over 30). |
| Text-layer quality | All 510 PDFs were profiled. Weak or mixed text layers were over-sampled to about 40% of the selection. |
| Split | **50 test / 10 dev.** Prompts were tuned on dev only. Every number in this README comes from **test**. |

**The benchmark is too clean, so a messy version was added.** Profiling found a median of 2,750
characters of embedded text per page; only 3 of 510 PDFs have a weak text layer. Real company
intake (faxes, photocopies, phone scans) looks very different. To test that case, the pipeline
makes a **synthetic scanned copy** of 18 contracts (`data/degrade.py`):
- rasterised at 150 dpi and skewed by up to ±1.2°
- blurred, speckled and JPEG-compressed
- text layer removed

The labels don't change, so any drop in accuracy on a scanned copy comes from parsing alone.

---

## 4. Results

The benchmark was run as three experiments. Each one compares configurations on **the same set of
documents**.

### 4.1 Model choice

Parser: pypdf. 49 test contracts completed by all three models.

| Model | Tier | Macro-F1 (95% CI) | Precision | Recall | Cost / contract | Latency | Valid on 1st pass |
|---|---|---|---|---|---|---|---|
| DeepSeek v4.1 Flash | budget | **0.788** (0.729–0.815) | 0.839 | 0.884 | **$0.009** | 48 s | 80% |
| Claude Sonnet 5.5 | premium | 0.786 (0.727–0.821) | **0.862** | 0.888 | $0.103 | **18 s** | 90% |
| Gemini 3.7 Flash | mid | 0.781 (0.720–0.809) | 0.835 | **0.889** | $0.035 | 34 s | **100%** |

![Model choice](reports/e1_models.png)

How to read this:
- **Accuracy is a tie.** The paired differences are within ±0.03, and every interval includes 0.
- **Cost is not a tie.** The premium model costs 12× as much as the budget one.
- **What the premium model does buy:**
  - **Speed:** it is 2.7× faster, which matters for interactive use.
  - **Precision:** it makes slightly fewer false flags.

  Neither benefit matters much for batch processing.
- **Why macro-F1 is lower than precision and recall:** macro-F1 averages over the 41 fields, and
  rare fields with few examples pull the average down. That is deliberate, so weak fields can't
  hide behind common ones.

### 4.2 Parser choice on born-digital PDFs

Extraction model: DeepSeek v4.1 Flash. All 50 test contracts.

| Parser | Macro-F1 (95% CI) | Parse cost / contract | Total cost / contract | Latency |
|---|---|---|---|---|
| pypdf (text layer) | 0.784 (0.726–0.809) | $0.0001 | **$0.009** | 48 s |
| Docling (local layout + OCR) | 0.783 (0.723–0.811) | $0.003 (est. compute) | $0.011 | 59 s |
| LlamaParse v2 (cost-effective tier) | 0.785 (0.725–0.811) | $0.096 | $0.105 | 47 s |

When a PDF already has a good text layer, no parser improves on reading it directly. LlamaParse
makes each contract **12× more expensive for +0.000 F1**.

### 4.3 Robustness to scanned documents

Extraction model: DeepSeek v4.1 Flash. The same 15 contracts, clean vs scanned copy.

| Parser | Clean F1 | Scanned F1 | Change | Cost / scanned contract | Latency (scanned) | Data leaves premises? |
|---|---|---|---|---|---|---|
| pypdf | 0.784 | **0.000** | −0.784 | $0.001 | 5 s | no |
| Docling | 0.770 | 0.742 | −0.026 | $0.017 (est.) | 97 s | **no** |
| LlamaParse | 0.803 | 0.782 | −0.012 | $0.062 | 50 s | yes |
| Multimodal | 0.806 | **0.797** | **−0.010** | $0.022 | 46 s | yes |

![Scan robustness](reports/e3_scans.png)

- **Multimodal and LlamaParse are equally accurate on scans** (paired difference +0.005, CI −0.033
  to +0.039). Multimodal costs about a third as much.
- **Multimodal vs Docling on scans:** +0.045, CI −0.010 to +0.096. This points to multimodal being
  better but isn't conclusive with 15 contracts.
- **The silent-failure risk:** on scans, pypdf produced empty records that were 93% schema-valid.
  This is why the pipeline has a parse-quality gate. The benchmark switches it off (`--no-gate`)
  so that each parser is measured as it is.
- **What the gate does with these files:** of the 65 test PDFs, all 50 digital ones stay on pypdf
  and all 15 scans go to multimodal. The margin is wide: pypdf finds 0 characters per page on
  every scan and at least 358 on every digital file.

### 4.4 Accuracy by field type and category

![Field types](reports/field_types.png)

| Field type | Example fields | DeepSeek | Gemini | Claude | Operational read-out |
|---|---|---|---|---|---|
| Jurisdiction | Governing law | 0.96 | 0.96 | 0.96 | Auto-accept |
| Entity | Document name, parties | 0.95 | 0.95 | 0.94 | Auto-accept |
| Duration | Renewal term, notice period | 0.89 | 0.95 | 0.95 | Auto-accept; spot-check |
| Date | Agreement, effective and expiration dates | 0.83 | 0.86 | 0.88 | Review expiration dates |
| Clause (yes/no) | 33 legal provisions | 0.82 | 0.81 | 0.83 | Review weak clauses |

Results for the budget model, on fields with at least 5 contracts where the clause exists:

| Strongest fields | F1 | | Weakest fields | F1 | Failure mode |
|---|---|---|---|---|---|
| Anti-Assignment (n=39) | 1.00 | | Volume Restriction (n=5) | 0.18 | Low precision and recall (0.17 / 0.20); very rare category |
| Document Name (n=49) | 1.00 | | No-Solicit of Customers (n=5) | 0.55 | Mixed errors; very rare category |
| Insurance (n=14) | 0.97 | | Competitive Restriction Exception (n=10) | 0.61 | Over-flagged (precision 0.43, recall 1.00) |
| Audit Rights (n=27) | 0.96 | | IP Ownership Assignment (n=12) | 0.64 | Mixed errors |
| Governing Law (n=43) | 0.96 | | Uncapped Liability (n=9) | 0.64 | Over-flagged (precision 0.50); confused with a liability cap |
| No-Solicit of Employees (n=9) | 0.95 | | Expiration Date (n=43) | 0.71 | Misses end dates that must be computed from a term length |
| Agreement Date (n=47) | 0.95 | | Post-Termination Services (n=22) | 0.75 | Over-flagged; quotes often don't match the lawyers' spans (evidence precision 0.31) |
| Parties (n=49) | 0.93 | | Non-Compete (n=15) | 0.76 | Mixed errors |

The full 41-field × 5-configuration heatmap is in [REPORT.md §5](REPORT.md). It shows that the
weak fields are weak **for every model and every parser**. The problem is how the categories are
defined, not which model is used, so a targeted second pass will help more than a bigger model.

### 4.5 Effect of prompt tuning

This was measured on the dev split only. Adding explicit annotation conventions for the six
most-confused categories raised micro-F1 from **0.851 to 0.884** (recall 0.86 → 0.90) and removed
all partial records. Every run stores a `PROMPT_VERSION`, so before/after comparisons can be
reproduced.

### 4.6 Second pass on the weak fields

The first pass asks 41 questions at once, with one line of definition each. The second pass asks
eight, with the full definition and common traps, and makes the model write its reasoning first.
Its answers replace the first-pass answers.

**How it was tested.** The eight fields were picked *because* they scored badly on the test set, so
a re-run there would look better by chance alone. Instead, 130 contracts not used before were drawn
at random: 50 to tune the definitions, then 80 to measure the final version, once.

| Contracts | Weak-field F1 | Change (95% CI) | False positives | Misses | All 41 fields | Added cost |
|---|---|---|---|---|---|---|
| **Holdout (80)** | **0.648 → 0.740** | **+0.092 (+0.041 to +0.151)** | 79 → 62 | 42 → 34 | 0.735 → 0.753 | $0.004 |
| Test (50) | 0.596 → 0.674 | +0.078 (+0.015 to +0.152) | 59 → 62 | 34 → 26 | 0.784 → 0.799 | $0.008 |

- **Biggest gains on holdout:** Volume Restriction (0.33 → 0.71), Competitive Restriction Exception
  (0.38 → 0.58) and Uncapped Liability (0.73 → 0.84).
- **Little or no change:** IP Ownership, Non-Compete, Post-Termination Services and No-Solicit of
  Customers. **Expiration Date slipped** from 0.74 to 0.71 on holdout, though it rose on test.
- **These fields still need review.** Many remaining errors are judgement calls: several contracts
  contain an explicit liability carve-out that CUAD labels as absent.
- The numbers in §4.1–4.4 are first pass only, so they stay comparable with each other.

To repeat it: `make second-pass`. Per-field results are in [REPORT.md §7](REPORT.md).

---

## 5. Data quality and schema validation

LLM output is treated as untrusted input. It passes through five layers before anything is
stored. The last column covers all 324 test runs.

| Layer | Check | On failure | Observed |
|---|---|---|---|
| 1. Structured output | The provider enforces the JSON schema (strict mode). | Fall back to JSON mode with the schema in the prompt. | Needed on **49/49 Claude runs** (no OpenRouter provider supports strict mode for that model) |
| 2. Semantic rules | ISO dates are real; "present" requires a quote; "absent" forbids one; value and unit agree; at least two parties. | Errors are sent back to the model. | Triggered on 14% of runs; **duration fields cause most of them** (value without a unit, or the reverse) |
| 3. Repair loop | Up to 2 correction rounds. Truncated output is not replayed; the task is restated with tighter limits instead. | Move to salvage. | **100%** of triggered errors repaired |
| 4. Field salvage | Each field is validated on its own. | That field is blanked and flagged; the other 40 are kept. | 0 records needed it |
| 5. Grounding | Every "verbatim" quote is fuzzy-searched in the source text. | The quote is flagged as ungrounded. | **0.48%** of 6,230 quotes ungrounded |

Every event is logged in the `validation_events` table with its run, attempt, stage and field.
That gives a complete audit trail of what was corrected and why.

**Lesson learned (finding 4):** schema validation checks the *form* of an answer, not whether the
input was usable. The parse-quality gate (`parsing/gate.py`) covers that gap. It checks characters
of text per page before any extraction money is spent. The threshold is `CIQ_MIN_CHARS_PER_PAGE`.

---

## 6. How accuracy is measured

- **Unit of measurement:** one field in one contract. Results are rolled up into per-field
  precision, recall and F1, then by field type, model, parser and document type.
- **Counting rules:**
  - **TP** (true positive): the value is correct.
  - **FP** (false positive): a value was given but is wrong, or the field doesn't exist.
  - **FN** (false negative): the field exists but was missed or wrong.
  - A wrong answer therefore counts **against both precision and recall**.
- **Matching rules by field type:**

| Type | Rule |
|---|---|
| Clause | Present/absent compared with the lawyer label |
| Date | Compared only on the parts the annotator could determine (e.g. year-only labels) |
| Duration | Converted to days with ±4% tolerance ("12 months" = "1 year") |
| Jurisdiction | Normalised name containment ("State of New York" = "New York") |
| Parties | One-to-one fuzzy matching, scored per party |
| Evidence | Quote overlaps a labelled span (token Jaccard ≥ 0.5, the CUAD paper's threshold) |

- **Uncertainty:** 95% confidence intervals come from a document-level bootstrap (2,000
  resamples, resampling whole contracts). Comparisons between configurations reuse the same
  resampled contracts for both sides (paired differences). See `eval/stats.py`.
- **Scorer sanity check:** feeding the lawyer labels back in as predictions scores **macro-F1
  0.998** over all 510 contracts. The remaining 0.2% is noise in the labels themselves (e.g. dates
  annotated as `[]/[]/[]`).
- **Leakage control:** first-pass prompts were tuned on dev only. The second pass was tuned on its
  own 50 contracts. Test results were used once, to choose which eight fields to re-read, which is
  why the second pass is judged on separate holdout contracts.

---

## 7. Cost model and controls

| Component | Unit cost (measured) | Notes |
|---|---|---|
| Extraction, budget model | $0.009 / contract | Real spend reported by OpenRouter (`usage.cost`) |
| Second pass, budget model | $0.004–0.008 / contract | Adds 24–35 s |
| Extraction, premium model | $0.103 / contract | |
| pypdf | ≈ $0 | About 1 s per contract |
| Docling | ≈ $0.003 / contract (clean), $0.007 (scanned) | Estimated compute at Cloud Run CPU rates |
| LlamaParse v2, cost-effective tier | $0.0045 / page | 3 credits/page at $1.50 per 1,000 credits |
| Multimodal parsing | ≈ $0.0011 / page | Gemini 3.1 Flash Lite reading page images |
| **Total benchmark spend** | **$11.32 OpenRouter + $5.61 LlamaCloud** | Includes dev tuning, prompt v1 and the second-pass experiment |

Controls:
- **Spend cap per run.** A hard cap (`CIQ_MAX_SPEND_USD`) stops a run before it exceeds its
  budget.
- **Results are cached.** Each result is keyed by document, parser, model and prompt version, so
  nothing is billed twice.
- **Limited retries.** Only transient errors are retried: rate limits and 5xx responses.
- **Watch provider limits.** OpenRouter holds credit for requests still in flight. With 6–8
  parallel calls, a per-key spending limit tripped before the account balance ran out.
  Concurrency should be sized against the key limit, not just the balance.

---

## 8. Risks, limitations and governance

| Area | Position |
|---|---|
| **Sample size** | E1 and E2 use about 50 contracts; E3 uses 15. Confidence intervals are reported throughout. Differences smaller than about 0.03 F1 (E1/E2) or 0.05 (E3) should be read as ties. |
| **Synthetic scans** | Simulated degradation stands in for real scans; it doesn't replace them. Validate on a sample of real intake before relying on the scan results. |
| **Mixed PDFs** | The gate averages over the whole document, so a digital contract with a few scanned pages passes and those pages are missed. A simple per-page rule would misfire: 25 of the 60 digital files parsed with pypdf have at least one near-empty page, such as a signature page. |
| **Completeness** | Claude Sonnet finished 49 of 50 test contracts before the spend cap; E1 uses those 49 for all models. Multimodal was run on the 15-contract scanned subset only, to stay within budget. |
| **Label noise** | CUAD labels are expert-made but imperfect. The scorer's own ceiling is 0.998. Some categories have very few positive examples (e.g. Price Restrictions n=1), so their per-field F1 is unstable. When the annotators highlighted an end-of-term clause but could not turn it into a date, the scorer counts "no date" as a miss, which understates Expiration Date. |
| **Data privacy** | With OpenRouter, contract text goes to third-party model providers. For confidential material, either request zero data retention (OpenRouter supports this per request) or keep the whole path local: Docling plus a self-hosted model. |
| **Human in the loop** | The system *assists* review. The weak fields (§4.4) and any flagged record should go to a reviewer. Supporting quotes make verification quick. |
| **Non-determinism** | Temperature is 0, but providers still vary. Runs record the model, schema mode and prompt version for reproducibility. |
| **Observability** | When Arize keys are set, every LLM call is traced to Arize with prompt, output, tokens, cost and document metadata, so failures can be sliced by model, parser and document. |

---

## 9. Running it

```bash
make setup              # Python venv + dependencies
cp .env.example .env    # add OPENROUTER_API_KEY (LlamaParse and Arize keys optional)
make data               # download CUAD, profile 510 PDFs, select 60, create scanned copies
make dev                # tune on 10 dev contracts (~$0.10)
make grid               # full benchmark (resumes from cache; capped spend)
make second-pass        # tune + holdout + test runs of the second pass (~$1.70)
make report             # writes REPORT.md + charts
make test               # 58 automated tests, no network or spend
```

**Test page and API in Docker** (needs only Docker and a filled-in `.env`):

```bash
make docker-build
make docker-run         # then open http://localhost:8080
```

Drop in a scanned PDF, or photos of the pages (JPG/PNG). The page shows the document next to the
extracted record, with the supporting quotes highlighted and the reasoning for each weak field.
Marking fields **Right** or **Wrong** builds up an accuracy score for your own documents, also
available from `GET /reviews`. Results are kept in the `contractiq-data` volume.

![Reviewing clauses: weak fields are marked "Check this one" and show the model's reasoning](reports/ui_review.png)

Uploaded text goes to the model provider through OpenRouter and, if Arize keys are set, to Arize.
Don't upload confidential contracts unless you may share them. The page has no login: `make
docker-run` serves it on your own machine only, and the Cloud Run deployment is private.

**API without Docker:**

```bash
make api
curl -F file=@contract.pdf "localhost:8080/extract"
```

**Batch runs and single files** use the same routing by default (`--parsers auto`):

```bash
.venv/bin/contractiq run --variants original,scanned --max-spend 1
.venv/bin/contractiq extract contract.pdf
```

Naming a parser (`--parsers pypdf` or `?parser=pypdf`) uses only that parser. A file it can't read
is stored as an error in batch runs and rejected with HTTP 422 by the API.

| Endpoint | Returns |
|---|---|
| `GET /` | The test page |
| `POST /extract?parser=&model=&second_pass=` | The structured record, the parser actually used, cost, validation status, repair events and ungrounded fields |
| `GET /documents/{run_id}` | A stored run, for audit |
| `PUT /documents/{run_id}/review` | Records a right/wrong verdict on one field |
| `GET /reviews` | Accuracy on uploaded documents, by field and parser |
| `GET /metrics` | Benchmark accuracy per configuration and field type |
| `GET /healthz` | Liveness check and prompt version (local and Docker only: Cloud Run reserves this path, so use `/options` there) |

**Deploy to Google Cloud Run.** One-time setup in your project:

```bash
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
gcloud artifacts repositories create contractiq --repository-format=docker --location=europe-west4
gcloud iam service-accounts create contractiq-api
```

Then store `openrouter-api-key`, `arize-api-key` and `arize-space-id` in Secret Manager, and give
`contractiq-api` the *Secret Manager Secret Accessor* role on each. After that:

```bash
make deploy PROJECT=<gcp-project>
make open-cloud PROJECT=<gcp-project>   # then open http://localhost:8090
```

- The container is slim; the 2 GB local OCR engine is opt-in.
- It is private by default.
- API keys come from Secret Manager.
- It runs as a single instance with one worker, because DuckDB allows one writing process. Its
  storage is temporary: uploads and verdicts are lost when the instance restarts. For real use,
  move the store to a managed database.
- A snapshot of the benchmark results is baked into the image to serve `/metrics`.

---

## 10. Repository map

| Path | Purpose |
|---|---|
| `src/contractiq/data/` | CUAD download and label loading, stratified selection, synthetic scans |
| `src/contractiq/parsing/` | pypdf, Docling, LlamaParse v2 and multimodal parsers, with cache; `gate.py` is the quality gate |
| `src/contractiq/schema/contract.py` | The 41-field output schema and business-rule validators |
| `src/contractiq/extraction/` | OpenRouter client (cost capture, retries, spend cap), the validation strategy, and `second_pass.py` |
| `src/contractiq/eval/` | Normalisation, scoring, bootstrap statistics, gold-label sanity check |
| `src/contractiq/store/db.py` | DuckDB tables and analytics views |
| `src/contractiq/api/` | FastAPI service and the test page |
| `src/contractiq/report.py` | Generates REPORT.md and the charts |
| `scripts/run_grid.sh`, `scripts/run_grid_finish.sh` | The exact benchmark that was run |
| `tests/` | Schema, scoring, normalisation, quality-gate and API tests |
| `.github/workflows/tests.yml` | On every push: the tests on Python 3.11 and 3.13, plus a Docker build that starts the app |

---

## 11. Next steps

1. **Route by confidence.** Auto-accept grounded answers on high-precision fields, queue the rest
   for review, and measure the reviewer time saved.
2. **Validate on real scanned intake.** The test page collects right/wrong verdicts for this. Run
   a sample from an actual contract repository to confirm the synthetic-scan results.
3. **Fix Expiration Date.** The second pass didn't help it. Extracting the start date and term
   length, then computing the end date in code, is the next thing to try.

---

## 12. Licence

The code is released under the [MIT licence](LICENSE). CUAD is by The Atticus Project, licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); it is downloaded by `make data`
and not redistributed here.
