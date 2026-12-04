"""Baseline: read the PDF's embedded text layer. Free and fast; useless on scans."""
from __future__ import annotations

import time
from pathlib import Path

from pypdf import PdfReader

from contractiq.parsing.base import COMPUTE_USD_PER_SECOND, ParsedDoc


class PypdfParser:
    name = "pypdf"

    def parse(self, pdf_path: Path) -> ParsedDoc:
        t0 = time.perf_counter()
        reader = PdfReader(str(pdf_path))
        parts = [f"[page {i}]\n{(p.extract_text() or '').strip()}"
                 for i, p in enumerate(reader.pages, 1)]
        dt = time.perf_counter() - t0
        return ParsedDoc(self.name, "\n\n".join(parts), len(reader.pages), dt,
                         compute_cost_usd=dt * COMPUTE_USD_PER_SECOND)
