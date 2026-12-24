"""Parse-quality gate: stop unreadable parses before the LLM sees them.

An LLM given an empty document correctly returns an empty record, and that record passes
schema validation. So a failed parse has to be caught here, on the text itself.

The default threshold (100 non-whitespace characters per page) separates the benchmark
cleanly: every scanned copy read by pypdf scores 0, and the sparsest real parse scores 358.
It is a whole-document average, so a few scanned pages inside a digital PDF are not caught.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from contractiq.config import get_settings
from contractiq.extraction.llm import BudgetExceeded
from contractiq.parsing.base import ParsedDoc, Parser, cached_parse

log = logging.getLogger(__name__)

AUTO = "auto"                                # pypdf first, multimodal if the text is too thin
PRIMARY, FALLBACK = "pypdf", "multimodal"
_PAGE_MARKER = re.compile(r"\[page \d+\]", re.IGNORECASE)


class UnreadableDocument(ValueError):
    """The parser returned too little text to extract from."""


def chars_per_page(doc: ParsedDoc) -> float:
    """Non-whitespace characters per page, ignoring the '[page N]' markers parsers add."""
    return len(re.sub(r"\s+", "", _PAGE_MARKER.sub("", doc.text))) / max(doc.pages, 1)


def is_readable(doc: ParsedDoc) -> bool:
    return chars_per_page(doc) >= get_settings().min_chars_per_page


def _require_readable(doc: ParsedDoc) -> ParsedDoc:
    if not is_readable(doc):
        raise UnreadableDocument(
            f"{doc.parser} found {chars_per_page(doc):.0f} characters per page "
            f"(minimum {get_settings().min_chars_per_page})")
    return doc


def parsers_needed(name: str) -> list[str]:
    return [PRIMARY, FALLBACK] if name == AUTO else [name]


def parse_document(name: str, pdf_path: Path, get: Callable[[str], Parser],
                   *, gate: bool = True) -> ParsedDoc:
    """Parse `pdf_path`, raising UnreadableDocument rather than returning unusable text.

    'auto' retries with the multimodal parser; `ParsedDoc.parser` says which one was used and
    `meta['fallback_reason']` why. A parser named explicitly is never swapped for another.
    `gate=False` skips the check for named parsers (the benchmark measures raw parsers).
    """
    if name != AUTO:
        doc = cached_parse(get(name), pdf_path)[0]
        return _require_readable(doc) if gate else doc

    first: ParsedDoc | None = None
    try:
        first = cached_parse(get(PRIMARY), pdf_path)[0]
        return _require_readable(first)
    except Exception as e:  # noqa: BLE001 - unreadable or crashed: both go to the fallback
        reason = str(e)
    log.info("%s: %s; using %s", pdf_path.name, reason, FALLBACK)
    try:
        doc = _require_readable(cached_parse(get(FALLBACK), pdf_path)[0])
    except (UnreadableDocument, BudgetExceeded):
        raise
    except Exception as e:
        raise RuntimeError(f"{reason}; fallback {FALLBACK} failed: {e}") from e
    # Charge the document for both attempts.
    return replace(
        doc,
        latency_s=doc.latency_s + (first.latency_s if first else 0.0),
        api_cost_usd=doc.api_cost_usd + (first.api_cost_usd if first else 0.0),
        compute_cost_usd=doc.compute_cost_usd + (first.compute_cost_usd if first else 0.0),
        meta={**doc.meta, "fallback_reason": reason})
