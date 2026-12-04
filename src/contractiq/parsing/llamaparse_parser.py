"""LlamaParse (v2 Parse API, `llama-cloud` SDK): hosted parser billed in credits per page.

Tier `cost_effective` = 3 credits/page; credits cost $1.50 per 1,000 on pay-as-you-go
(developers.llamaindex.ai/llamaparse/general/pricing), i.e. ~$0.0045/page. When the job
reports its real credit usage we bill that; otherwise pages x tier rate.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from contractiq.config import get_settings
from contractiq.parsing.base import ParsedDoc

CREDITS_PER_PAGE = {"fast": 1, "cost_effective": 3, "agentic": 10, "agentic_plus": 25}


class LlamaParseParser:
    name = "llamaparse"

    def __init__(self) -> None:
        self.tier = os.getenv("LLAMAPARSE_TIER", "cost_effective")
        self.usd_per_credit = float(os.getenv("LLAMAPARSE_USD_PER_1K_CREDITS", "1.50")) / 1000

    def parse(self, pdf_path: Path) -> ParsedDoc:
        from llama_cloud import LlamaCloud

        key = get_settings().llama_cloud_api_key
        if not key:
            raise RuntimeError("LLAMA_CLOUD_API_KEY not set; LlamaParse parser unavailable")
        t0 = time.perf_counter()
        client = LlamaCloud(api_key=key)
        with open(pdf_path, "rb") as f:
            result = client.parsing.parse(
                upload_file=(pdf_path.name, f, "application/pdf"),
                tier=self.tier, version="latest", expand=["markdown", "usage"],
                timeout=900,
            )
        job = result.job
        if getattr(job, "status", "COMPLETED") != "COMPLETED":
            raise RuntimeError(f"LlamaParse job {job.id} {job.status}: {job.error_message}")
        pages = result.markdown.pages if result.markdown else []
        ok = [p for p in pages if p.success]
        if not ok:
            raise RuntimeError(f"LlamaParse returned no pages for {pdf_path.name}")
        text = "\n\n".join(f"[page {p.page_number}]\n{p.markdown}" for p in ok)
        usage = getattr(job, "usage", None)
        credits = getattr(usage, "credits", None) if usage else None
        if credits is None:
            credits = len(pages) * CREDITS_PER_PAGE.get(self.tier, 3)
        return ParsedDoc(
            self.name, text, len(pages), time.perf_counter() - t0,
            api_cost_usd=credits * self.usd_per_credit,
            meta={"tier": self.tier, "credits": credits, "job_id": job.id,
                  "failed_pages": len(pages) - len(ok)},
        )
