"""Contract text -> validated ContractExtraction, with a layered validation strategy.

Layer 1  JSON-schema structured output (strict) enforced by the provider.
         If no provider for the model supports it, fall back to JSON mode + schema in prompt.
Layer 2  Pydantic semantic validation (dates, coherence, party count ...).
Layer 3  Repair loop: validation errors are fed back to the model (max N attempts).
Layer 4  Field-level salvage: still-invalid fields are replaced by an empty value and
         flagged, so one bad field never discards the other 40.
Post     Grounding check: every "verbatim" excerpt is searched for in the source text;
         misses are flagged as ungrounded (hallucination signal).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from openai import APIStatusError
from openai.lib._parsing._completions import type_to_response_format_param
from pydantic import BaseModel, ValidationError

from contractiq.config import get_settings
from contractiq.eval.normalize import is_grounded, norm_text
from contractiq.extraction import llm
from contractiq.schema.contract import (
    FIELDS, FIELDS_BY_KEY, ContractExtraction, FieldSpec, FieldType, empty_field, field_model,
)

# Bump whenever SYSTEM_PROMPT / schema changes; stored with every run.
PROMPT_VERSION = 2

SYSTEM_PROMPT = """You are a meticulous contracts analyst. Extract the requested fields from the \
commercial contract the user provides and return JSON matching the schema exactly.

Rules:
- Base every answer ONLY on the contract text. Never guess.
- `excerpts` must be copied verbatim from the contract (exact wording, no paraphrase, no ellipses). \
Give at most 3 excerpts per field, each the shortest span that fully supports the answer (<= 400 chars).
- Clause fields: present=true only if the contract actually contains such a provision; \
if present=false, excerpts must be [].
- Dates: ISO format YYYY-MM-DD (or YYYY-MM / YYYY when partially stated). Agreement Date is the date \
the contract is dated/signed; Effective Date only if a distinct effective date is stated. \
Expiration Date: end of the initial term; compute it if the term is stated relative to a known date; \
'perpetual' if the contract has no fixed end. null when not determinable.
- Durations: renewal_term is the length of each renewal period (e.g. successive 1-year terms -> 1 years); \
notice_period_to_terminate_renewal is the advance notice needed to prevent renewal.
- Parties: full legal entity/person names of every signatory party, without defined-term nicknames.
- Governing law: the jurisdiction name only (e.g. "New York", "Ontario, Canada").

Commonly confused categories (follow these annotation conventions):
- competitive_restriction_exception: ONLY carve-outs/exceptions to a non-compete, exclusivity or no-solicit restriction. false if the contract has no such restriction.
- price_restrictions: ONLY limits on a party's ability to raise or lower prices (price caps, price freezes, required price reductions). Ordinary price lists, fees or payment terms are NOT price restrictions.
- liquidated_damages: pre-agreed damage amounts or termination fees; not indemnities or general remedies.
- volume_restriction: fee increases or consent required when usage exceeds a threshold; not minimum purchase commitments.
- uncapped_liability vs cap_on_liability: a liability cap (incl. exclusions of consequential damages or a time limit to bring claims) -> cap_on_liability; carve-outs where liability is NOT capped -> uncapped_liability.
- post_termination_services: obligations that continue after termination/expiration (transition assistance, wind-down, sell-off periods, continued support); not mere survival clauses.
"""

FIELD_GUIDE = "\n".join(f"- {s.key} ({s.ftype.value}): {s.description}" for s in FIELDS)


def response_format(schema: type[BaseModel] = ContractExtraction) -> dict:
    return type_to_response_format_param(schema)  # type: ignore[return-value]


@dataclass
class ValidationEvent:
    attempt: int
    stage: str          # json_decode | pydantic | salvage | grounding | mode_fallback
    field: str | None
    message: str


@dataclass
class ExtractionResult:
    record: dict
    status: str                     # valid_first_pass | repaired | partial
    attempts: int
    response_mode: str              # json_schema | json_object
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    n_chunks: int = 1
    events: list[ValidationEvent] = field(default_factory=list)
    ungrounded: dict[str, int] = field(default_factory=dict)  # field -> # ungrounded excerpts
    model: str = ""
    prompt_version: int = PROMPT_VERSION
    second_pass_version: int | None = None                    # set when the weak fields were re-read
    reasoning: dict[str, str] = field(default_factory=dict)   # field -> second-pass reasoning


def _errors_by_field(e: ValidationError) -> dict[str | None, list[str]]:
    out: dict[str | None, list[str]] = {}
    for err in e.errors():
        loc = err.get("loc", ())
        key = str(loc[0]) if loc else None
        path = ".".join(str(x) for x in loc)
        out.setdefault(key, []).append(f"{path}: {err.get('msg')}")
    return out


def _user_message(text: str) -> str:
    return f"Fields to extract:\n{FIELD_GUIDE}\n\n<contract>\n{text}\n</contract>"


class _Call:
    """Accumulates cost/tokens over every LLM call made for one extraction."""

    def __init__(self, model: str, schema: type[BaseModel] = ContractExtraction):
        self.model = model
        self.schema = schema
        self.cost = 0.0
        self.pt = 0
        self.ct = 0
        self.latency = 0.0
        self.mode = "json_schema"
        self.events: list[ValidationEvent] = []
        self.last_finish: str | None = None

    def __call__(self, messages: list[dict]) -> str:
        try:
            if self.mode == "json_schema":
                res = llm.chat(self.model, messages, response_format=response_format(self.schema),
                               max_tokens=16000)
            else:
                res = llm.chat(self.model, messages, response_format={"type": "json_object"},
                               max_tokens=16000, require_parameters=False)
        except APIStatusError as e:
            # 400/404 from OpenRouter when no provider supports strict json_schema for model.
            if self.mode == "json_schema" and e.status_code in (400, 404):
                self.events.append(ValidationEvent(0, "mode_fallback", None, str(e)[:300]))
                self.mode = "json_object"
                messages = [messages[0], {"role": "user", "content": messages[1]["content"]
                            .replace("Fields to extract:", _json_mode_header(self.schema), 1)}] + messages[2:]
                return self(messages)
            raise
        self.cost += res.cost_usd
        self.pt += res.prompt_tokens
        self.ct += res.completion_tokens
        self.latency += res.latency_s
        self.last_finish = res.raw.get("finish_reason")
        return res.content


def _json_mode_header(schema_model: type[BaseModel] = ContractExtraction) -> str:
    schema = response_format(schema_model)["json_schema"]["schema"]
    return (f"Return ONLY a JSON object matching this JSON Schema:\n{json.dumps(schema)}\n\n"
            "Fields to extract:")


def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0]
    return s.strip()


def _extract_one(text: str, call: _Call, max_repairs: int, *, system: str = SYSTEM_PROMPT,
                 user: str | None = None, schema: type[BaseModel] = ContractExtraction,
                 specs: list[FieldSpec] = FIELDS, model_for=field_model) -> tuple[dict, str, int]:
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user or _user_message(text)},
    ]
    obj: Any = None
    for attempt in range(1, max_repairs + 2):
        content = call(messages)
        try:
            obj = json.loads(_strip_fences(content))
        except json.JSONDecodeError as e:
            call.events.append(ValidationEvent(
                attempt, "json_decode", None, f"finish={call.last_finish}: {e}"[:300]))
            # Don't replay the broken output (costly, and usually truncated): restate the task.
            messages = messages[:2] + [{"role": "user", "content":
                "Your previous answer was not valid/complete JSON. Return the complete JSON "
                "object only; keep each excerpt short (one sentence) and at most 2 per field."}]
            continue
        try:
            rec = schema.model_validate(obj).model_dump()
            return rec, ("valid_first_pass" if attempt == 1 else "repaired"), attempt
        except ValidationError as e:
            errs = _errors_by_field(e)
            for k, msgs in errs.items():
                for m in msgs:
                    call.events.append(ValidationEvent(attempt, "pydantic", k, m[:300]))
            if attempt <= max_repairs:
                listing = "\n".join(m for ms in errs.values() for m in ms)
                messages += [{"role": "assistant", "content": content},
                             {"role": "user", "content":
                              "Your JSON failed validation:\n" + listing +
                              "\nFix ONLY these problems (re-check the contract text) and return "
                              "the complete corrected JSON object."}]
    # Layer 4: salvage field by field.
    obj = obj if isinstance(obj, dict) else {}
    rec: dict = {}
    for s in specs:
        try:
            rec[s.key] = model_for(s.key).model_validate(obj.get(s.key)).model_dump()
        except ValidationError as e:
            raw = obj.get(s.key)
            if s.key == "parties" and isinstance(raw, dict) and isinstance(raw.get("names"), list):
                # Soft rule: keep a lone party name rather than discarding it.
                rec[s.key] = {"names": [str(n) for n in raw["names"]],
                              "excerpts": [str(x) for x in raw.get("excerpts") or []]}
            else:
                rec[s.key] = empty_field(s)
            call.events.append(ValidationEvent(max_repairs + 1, "salvage", s.key,
                                               e.errors()[0].get("msg", "")[:300]))
    return rec, "partial", max_repairs + 1


def _chunks(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


def _merge(records: list[dict], specs: list[FieldSpec] = FIELDS) -> dict:
    """Merge chunk-level records: OR presence, union excerpts, first non-null value wins."""
    merged: dict = {}
    for s in specs:
        vals = [r[s.key] for r in records]
        ex: list[str] = []
        for v in vals:
            ex += [e for e in v.get("excerpts", []) if e not in ex]
        if s.ftype is FieldType.CLAUSE:
            present = any(v["present"] for v in vals)
            merged[s.key] = {"present": present, "excerpts": ex[:5] if present else []}
        elif s.key == "parties":
            names: list[str] = []
            for v in vals:
                names += [n for n in v["names"] if n not in names]
            merged[s.key] = {"names": names, "excerpts": ex[:5]}
        else:
            first = next((v for v in vals if v.get("value") is not None or v.get("unit")), vals[0])
            merged[s.key] = {**first, "excerpts": ex[:5]}
    return merged


def _grounding(record: dict, source: str) -> tuple[dict[str, int], list[ValidationEvent]]:
    src = norm_text(source)
    bad: dict[str, int] = {}
    events = []
    for key, val in record.items():
        n = sum(1 for e in val.get("excerpts", []) if not is_grounded(e, src))
        if n:
            bad[key] = n
            events.append(ValidationEvent(0, "grounding", key, f"{n} excerpt(s) not found in source"))
    return bad, events


def extract(text: str, model: str) -> ExtractionResult:
    s = get_settings()
    call = _Call(model)
    chunks = _chunks(text, s.max_chars_per_call, s.chunk_overlap_chars)
    outs = [_extract_one(c, call, s.max_repair_attempts) for c in chunks]
    record = outs[0][0] if len(outs) == 1 else _merge([o[0] for o in outs])
    statuses = [o[1] for o in outs]
    status = ("partial" if "partial" in statuses
              else "repaired" if "repaired" in statuses else "valid_first_pass")
    ungrounded, gevents = _grounding(record, text)
    return ExtractionResult(
        record=record, status=status, attempts=max(o[2] for o in outs),
        response_mode=call.mode, cost_usd=call.cost, prompt_tokens=call.pt,
        completion_tokens=call.ct, latency_s=call.latency, n_chunks=len(chunks),
        events=call.events + gevents, ungrounded=ungrounded, model=model,
    )


__all__ = ["extract", "ExtractionResult", "ValidationEvent", "FIELDS_BY_KEY"]
