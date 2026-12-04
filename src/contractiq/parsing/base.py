from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from contractiq.config import get_settings

# Rough Cloud Run price for local-compute parsers (4 vCPU + 8 GiB, tier-1 region):
# 4 * $0.000024/vCPU-s + 8 * $0.0000025/GiB-s. Lets us put Docling on the same $ axis
# as paid APIs; documented as an estimate in the report.
COMPUTE_USD_PER_SECOND = 4 * 0.000024 + 8 * 0.0000025

# PDFium (pypdfium2) is not thread-safe: every pdfium call must hold this lock.
PDFIUM_LOCK = threading.Lock()


@dataclass
class ParsedDoc:
    parser: str
    text: str
    pages: int
    latency_s: float
    api_cost_usd: float = 0.0
    compute_cost_usd: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def total_cost_usd(self) -> float:
        return self.api_cost_usd + self.compute_cost_usd


class Parser(Protocol):
    name: str

    def parse(self, pdf_path: Path) -> ParsedDoc: ...


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def cached_parse(parser: Parser, pdf_path: Path) -> tuple[ParsedDoc, bool]:
    """Parse with an on-disk cache keyed by (parser, file hash). Returns (doc, cache_hit)."""
    cdir = get_settings().cache_dir / "parse" / parser.name
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"{file_hash(pdf_path)}.json"
    if cpath.exists():
        return ParsedDoc(**json.loads(cpath.read_text())), True
    doc = parser.parse(pdf_path)
    cpath.write_text(json.dumps(asdict(doc)))
    return doc, False
