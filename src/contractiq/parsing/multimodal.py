"""Multimodal parsing: render pages to images and have a vision LLM transcribe them.

Pages are sent in small batches so each response stays well under output limits;
batches run concurrently. Cost is the real OpenRouter-reported spend.
"""
from __future__ import annotations

import base64
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypdfium2 as pdfium

from contractiq.config import get_settings
from contractiq.extraction import llm
from contractiq.parsing.base import PDFIUM_LOCK, ParsedDoc

PROMPT = (
    "You are an OCR engine. Transcribe the attached contract page images to Markdown, "
    "verbatim, in reading order. Preserve headings, numbering, tables (as Markdown tables) "
    "and defined terms exactly. Do not summarise, translate, correct or omit text. "
    "Start each page with a line '[page N]' using the page numbers given."
)


def _render(pdf_path: Path, dpi: int, max_pages: int) -> list[str]:
    with PDFIUM_LOCK:
        return _render_locked(pdf_path, dpi, max_pages)


def _render_locked(pdf_path: Path, dpi: int, max_pages: int) -> list[str]:
    pdf = pdfium.PdfDocument(str(pdf_path))
    out = []
    for i, page in enumerate(pdf):
        if i >= max_pages:
            break
        img = page.render(scale=dpi / 72, grayscale=True).to_pil()
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        out.append(base64.b64encode(buf.getvalue()).decode())
    pdf.close()
    return out  # truncation (n > max_pages) is flagged in ParsedDoc.meta


class MultimodalParser:
    name = "multimodal"

    def __init__(self, model: str | None = None, pages_per_call: int = 3, workers: int = 4):
        s = get_settings()
        self.model = model or s.vision_model
        self.pages_per_call = pages_per_call
        self.workers = workers
        self.dpi = s.multimodal_dpi
        self.max_pages = s.multimodal_max_pages

    def _batch(self, start: int, images: list[str]) -> llm.LLMResult:
        content: list[dict] = [{"type": "text", "text": PROMPT + f"\nPages {start}-{start + len(images) - 1}."}]
        for b64 in images:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        return llm.chat(self.model, [{"role": "user", "content": content}], max_tokens=16000)

    def parse(self, pdf_path: Path) -> ParsedDoc:
        t0 = time.perf_counter()
        with PDFIUM_LOCK:
            _pdf = pdfium.PdfDocument(str(pdf_path))
            n_total = len(_pdf)
            _pdf.close()
        images = _render(pdf_path, self.dpi, self.max_pages)
        batches = [(i + 1, images[i:i + self.pages_per_call])
                   for i in range(0, len(images), self.pages_per_call)]
        with ThreadPoolExecutor(self.workers) as ex:
            results = list(ex.map(lambda b: self._batch(*b), batches))
        text = "\n\n".join(r.content for r in results)
        return ParsedDoc(
            self.name, text, len(images), time.perf_counter() - t0,
            api_cost_usd=sum(r.cost_usd for r in results),
            meta={"model": self.model, "calls": len(results),
                  "truncated": n_total > len(images), "total_pages": n_total,
                  "prompt_tokens": sum(r.prompt_tokens for r in results),
                  "completion_tokens": sum(r.completion_tokens for r in results)},
        )
