"""Synthetic "scanned" variants of contracts.

Profiling showed CUAD PDFs are almost all born-digital EDGAR exhibits (median 2.7k chars
of text layer per page; only 3/510 have weak text layers). Real-world intake is messier:
faxed, photocopied, phone-scanned. To make the parser comparison meaningful we create an
image-only copy of a subset of documents that mimics a mediocre office scan:
  * rasterised at 150 dpi, greyscale, no text layer
  * small random skew (±1.2°), speckle noise, mild blur
  * JPEG re-compression (quality 45)
Gold labels are unchanged, so any F1 drop is attributable to parsing alone.
"""
from __future__ import annotations

import io
import random
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageFilter

from contractiq.config import get_settings
from contractiq.parsing.base import PDFIUM_LOCK


def scanned_path(doc_id: str) -> Path:
    return get_settings().data_dir / "scanned" / f"{doc_id}.pdf"


def make_scanned(src: Path, doc_id: str, dpi: int = 150, seed: int = 0) -> Path:
    out = scanned_path(doc_id)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{seed}-{doc_id}")
    with PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(src))
        rendered = [p.render(scale=dpi / 72, grayscale=True).to_pil().convert("L") for p in pdf]
        pdf.close()
    pages: list[Image.Image] = []
    for img in rendered:
        img = img.rotate(rng.uniform(-1.2, 1.2), expand=False, fillcolor=255,
                         resample=Image.BILINEAR)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
        # speckle noise
        noise = Image.effect_noise(img.size, 18).point(lambda v: 0 if v < 40 else 255)
        img = Image.composite(img, noise, noise)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=45)
        pages.append(Image.open(io.BytesIO(buf.getvalue())).convert("L"))
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=dpi)
    return out
