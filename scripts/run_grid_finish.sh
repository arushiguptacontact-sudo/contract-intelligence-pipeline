#!/usr/bin/env bash
# Finish the benchmark inside the OpenRouter key's remaining limit (~$4.31 on 5 Dec 2026).
# Multimodal is restricted to the 15 docs that have scanned copies (clean + scanned).
set -u
CIQ="${CIQ:-.venv/bin/contractiq}"
CHEAP="deepseek/deepseek-v4.1-flash"
echo "== A. model comparison: retry failed jobs"
$CIQ run --parsers pypdf --split test --variants original --max-spend 1.7 --workers 3
echo "== B1. pypdf + llamaparse x $CHEAP, original + scanned"
$CIQ run --parsers pypdf,llamaparse --models "$CHEAP" --split test --variants original,scanned \
  --max-spend 0.7 --workers 3
echo "== B2. multimodal x $CHEAP, scanned subset only (15 docs x 2 variants)"
$CIQ run --parsers multimodal --models "$CHEAP" --split test --variants original,scanned \
  --scanned-subset --max-spend 0.9 --workers 3
echo "== done"; $CIQ summary
