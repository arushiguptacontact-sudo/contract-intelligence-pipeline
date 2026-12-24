"""Arize tracing via OpenInference.

* ARIZE_SPACE_ID + ARIZE_API_KEY set  -> traces go to Arize AX.
* PHOENIX_COLLECTOR_ENDPOINT set      -> traces go to a (local/self-hosted) Phoenix.
* neither                             -> tracing is a no-op.
Every OpenRouter call made through the OpenAI SDK becomes an LLM span with prompt,
output, token counts; `trace_context` adds doc/parser/model metadata for slicing.
"""
from __future__ import annotations

import contextlib
import logging
from functools import lru_cache

from contractiq.config import get_settings

log = logging.getLogger(__name__)


@lru_cache
def setup_tracing() -> str:
    s = get_settings()
    try:
        from openinference.instrumentation.openai import OpenAIInstrumentor
    except ImportError:
        return "disabled (install .[tracing])"
    if s.arize_space_id and s.arize_api_key:
        from arize.otel import register
        tp = register(space_id=s.arize_space_id, api_key=s.arize_api_key,
                      project_name=s.arize_project_name, verbose=False)
        target = "arize"
    elif s.phoenix_endpoint:
        from phoenix.otel import register
        tp = register(endpoint=s.phoenix_endpoint, project_name=s.arize_project_name,
                      batch=True, verbose=False)
        target = "phoenix"
    else:
        return "disabled"
    OpenAIInstrumentor().instrument(tracer_provider=tp)
    log.info("tracing enabled -> %s", target)
    return target


@contextlib.contextmanager
def trace_context(session_id: str, **metadata):
    try:
        from openinference.instrumentation import using_attributes
    except ImportError:
        yield
        return
    tags = [f"{k}:{v}" for k, v in metadata.items() if k in ("parser", "parser_used", "model", "variant")]
    with using_attributes(session_id=session_id, metadata=metadata, tags=tags):
        yield
