#!/usr/bin/env bash
# Full experiment grid used for REPORT.md. Sequential: DuckDB has a single writer.
# --no-gate: the benchmark measures each parser as it is, including its failures on scans.
set -u
CIQ="${CIQ:-.venv/bin/contractiq}"
CHEAP="deepseek/deepseek-v4.1-flash"
echo "== A. model comparison (pypdf x 3 models, test, original)"
$CIQ run --no-gate --parsers pypdf --split test --variants original --max-spend 4.5 --workers 6
echo "== B. parser comparison (API parsers x $CHEAP, original + scanned)"
$CIQ scan --split test
$CIQ run --no-gate --parsers pypdf,llamaparse,multimodal --models "$CHEAP" --split test \
  --variants original,scanned --max-spend 4 --workers 6
echo "== C. docling (local OCR/layout, slow on CPU)"
$CIQ run --no-gate --parsers docling --models "$CHEAP" --split test --variants original,scanned \
  --max-spend 1.5 --workers 6
echo "== done"; $CIQ summary
