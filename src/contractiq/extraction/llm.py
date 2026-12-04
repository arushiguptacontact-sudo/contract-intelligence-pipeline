"""Thin OpenRouter client (OpenAI SDK) with cost capture and retries.

OpenRouter specifics used here:
  * `usage: {include: true}` -> the response's usage block carries the real USD cost.
  * `provider: {require_parameters: true}` -> only route to providers that honour
    `response_format` (structured outputs), instead of silently ignoring it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from contractiq.config import get_settings


@dataclass
class LLMResult:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    provider: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class SpendGuard:
    """Process-wide budget guard; raises before a call would exceed the cap."""

    def __init__(self, cap_usd: float):
        self.cap = cap_usd
        self.spent = 0.0

    def check(self) -> None:
        if self.spent >= self.cap:
            raise BudgetExceeded(f"spend cap ${self.cap:.2f} reached (spent ${self.spent:.4f})")

    def add(self, usd: float) -> None:
        self.spent += usd


class BudgetExceeded(RuntimeError):
    pass


@lru_cache
def spend_guard() -> SpendGuard:
    return SpendGuard(get_settings().max_spend_usd)


@lru_cache
def client() -> OpenAI:
    s = get_settings()
    if not s.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example)")
    return OpenAI(
        base_url=s.openrouter_base_url,
        api_key=s.openrouter_api_key,
        default_headers={"X-Title": "contractiq"},
        timeout=600.0,
        max_retries=0,  # tenacity handles retries
    )


@lru_cache
def model_catalog() -> dict[str, dict]:
    """OpenRouter /models (public endpoint): pricing, context length, modalities."""
    r = httpx.get(f"{get_settings().openrouter_base_url}/models", timeout=30)
    r.raise_for_status()
    return {m["id"]: m for m in r.json()["data"]}


def validate_models(models: list[str]) -> list[str]:
    cat = model_catalog()
    missing = [m for m in models if m not in cat]
    if missing:
        raise ValueError(f"Unknown OpenRouter model ids: {missing}")
    return models


def supports_images(model: str) -> bool:
    arch = model_catalog().get(model, {}).get("architecture", {})
    return "image" in (arch.get("input_modalities") or [])


def _fallback_cost(model: str, pt: int, ct: int) -> float:
    pricing = model_catalog().get(model, {}).get("pricing", {})
    return pt * float(pricing.get("prompt", 0)) + ct * float(pricing.get("completion", 0))


def _retryable(e: BaseException) -> bool:
    if isinstance(e, (RateLimitError, APIConnectionError)):
        return True
    return isinstance(e, APIStatusError) and e.status_code >= 500


@retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(4),
       wait=wait_exponential(multiplier=2, min=2, max=30), reraise=True)
def chat(
    model: str,
    messages: list[dict],
    response_format: dict | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    require_parameters: bool = True,
) -> LLMResult:
    guard = spend_guard()
    guard.check()
    extra: dict[str, Any] = {"usage": {"include": True}}
    if response_format is not None and require_parameters:
        extra["provider"] = {"require_parameters": True}
    t0 = time.perf_counter()
    resp = client().chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,  # type: ignore[arg-type]
        extra_body=extra,
    )
    latency = time.perf_counter() - t0
    u = resp.usage
    pt = getattr(u, "prompt_tokens", 0) or 0
    ct = getattr(u, "completion_tokens", 0) or 0
    cost = (u.model_extra or {}).get("cost") if u is not None else None
    cost = float(cost) if cost is not None else _fallback_cost(model, pt, ct)
    guard.add(cost)
    choice = resp.choices[0]
    return LLMResult(
        content=choice.message.content or "",
        model=resp.model or model,
        prompt_tokens=pt,
        completion_tokens=ct,
        cost_usd=cost,
        latency_s=latency,
        provider=(resp.model_extra or {}).get("provider"),
        raw={"finish_reason": choice.finish_reason, "id": resp.id},
    )
