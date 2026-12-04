"""Docling: local layout analysis + OCR (the "OCR-style" parser).

No API cost; we charge estimated compute time so it sits on the same $ axis.
Docling only OCRs regions without a usable text layer, so born-digital PDFs stay fast.
"""
from __future__ import annotations

import time
from functools import cached_property
from pathlib import Path

from contractiq.parsing.base import COMPUTE_USD_PER_SECOND, ParsedDoc


class DoclingParser:
    name = "docling"

    @cached_property
    def _converter(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )

    def parse(self, pdf_path: Path) -> ParsedDoc:
        t0 = time.perf_counter()
        result = self._converter.convert(str(pdf_path))
        doc = result.document
        text = doc.export_to_markdown()
        dt = time.perf_counter() - t0
        return ParsedDoc(self.name, text, doc.num_pages(), dt,
                         compute_cost_usd=dt * COMPUTE_USD_PER_SECOND,
                         meta={"status": str(result.status)})
