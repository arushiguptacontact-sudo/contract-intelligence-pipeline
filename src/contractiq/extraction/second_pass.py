"""Targeted second pass over the eight fields the first pass gets wrong most often.

The first pass asks 41 questions at once with a one-line definition each. This pass re-reads
the contract for eight of them only, with CUAD's full category definitions, and makes the
model write its reasoning *before* its answer. It runs through the same validation and repair
loop; a field that still fails keeps its first-pass value.

The prompt and the merge rule were tuned on the 'tune' split and measured on 'holdout'
(data/selection_second_pass.csv), never on test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field, create_model

from contractiq.config import get_settings
from contractiq.extraction import extract as ex
from contractiq.schema.contract import (
    FIELDS_BY_KEY, _Base, field_model,
)

# Bump whenever the prompt, definitions or merge rule change; stored with every second pass.
SECOND_PASS_VERSION = 2

GUIDE: dict[str, str] = {
    "volume_restriction": (
        "A numeric limit on how much a party may use, order, store, copy, select or receive ('up to "
        "two units', 'not to exceed', a cap on users, copies, hours or quantity), or an extra charge "
        "or consent requirement once usage passes a stated threshold. NOT minimum commitments, volume "
        "discounts, royalty or price tiers that scale with sales or revenue, territory limits, budget "
        "overruns, or limits on share ownership."),
    "no_solicit_of_customers": (
        "A party may not contract with, solicit or divert the counterparty's CUSTOMERS or partners, "
        "during or after the contract. NOT a restriction on hiring employees, NOT a limit on using "
        "confidential or referral data, and NOT a general non-compete that never mentions customers."),
    "competitive_restriction_exception": (
        "First find a non-compete, exclusivity or no-solicit-of-customers restriction. Then answer "
        "present=true only if the contract states a specific activity, product, customer or territory "
        "that is carved out of THAT restriction. If there is no such restriction, or no exception to "
        "it, present=false. NOT an exception: the restriction's own territory, term or product scope; "
        "'except with prior consent' or a waiver; performing this agreement; or the restriction "
        "being suspended or ending."),
    "ip_ownership_assignment": (
        "Intellectual property CREATED by one party becomes the property of the counterparty, under "
        "the contract or on a stated event (work made for hire, 'hereby assigns all right, title and "
        "interest', developments by one party owned by the other). NOT each party keeping what it owned "
        "or develops itself, joint ownership, a licence, or goodwill from using the other's trademarks."),
    "uncapped_liability": (
        "A party's liability is expressly NOT limited for some breach: a liability cap or a waiver of "
        "consequential damages states that it does not apply to e.g. indemnity, confidentiality, IP "
        "infringement, gross negligence or wilful misconduct. NOT present merely because the contract "
        "has no cap or contains an indemnity, and NOT when the only carve-out is for death or personal "
        "injury or for fees already due."),
    "expiration_date": (
        "The date the INITIAL term ends. If a calendar date is stated, give it, even if the term could "
        "end sooner on some event. If the term is a length from a known date, add the length to that "
        "date and keep the same day: one year from 1 May 2006 is 2007-05-01, NOT 2007-04-30. If the "
        "start date is only planned or anticipated, use that date. Give 'perpetual' if the contract "
        "continues until terminated, including when it states no term and only says how either party may "
        "terminate. null only if the end depends on an event with no date. Ignore renewal terms."),
    "post_termination_services": (
        "After termination or expiration a party must keep PERFORMING, or may keep operating: transition "
        "or migration help, wind-down, sell-off of inventory, last-time buys, buy-back, transfer of "
        "IP, materials or data to the other party, continued support, supply or licence, or commissions "
        "and royalties on later sales. NOT a survival clause, NOT paying amounts already owed, NOT "
        "stopping use, returning or destroying items, NOT duties during a notice period."),
    "non_compete": (
        "A party may not compete with the counterparty, or may not sell, make, promote or handle "
        "competing products, or may not operate in some geography, business or technology sector. "
        "Includes not working with the counterparty's competitors. NOT an exclusive appointment that "
        "restricts only the party granting it, a limit on using confidential information, or a "
        "distributor being confined to its own territory."),
}
WEAK_FIELDS = list(GUIDE)

SYSTEM_PROMPT = """You are a senior contracts lawyer reviewing a contract for a few specific provisions \
that are easy to get wrong. Return JSON matching the schema exactly.

For every field:
1. Search the WHOLE contract, including exhibits and schedules, for candidate language.
2. In `reasoning`, name the section and say in one or two sentences whether it meets the definition, \
including its NOT conditions.
3. Then answer. A clause is present only if its text meets the definition; a related topic is not enough.

`excerpts` must be copied verbatim from the contract, at most 3 per field, each at most 400 characters. \
If a clause is absent, excerpts must be [].
Dates are ISO: YYYY-MM-DD, or YYYY-MM / YYYY if only partly known.
"""


def _review_model(key: str) -> type[BaseModel]:
    """The field's normal model with `reasoning` first, so the model reasons before it answers."""
    base = field_model(key)
    head = create_model("_Reason", __base__=_Base, reasoning=(str, Field(
        description="One or two sentences: the section found and whether it meets the definition.")))
    return create_model(f"Review_{base.__name__}", __base__=(base, head))


ReviewSchema: type[BaseModel] = create_model(
    "WeakFieldReview", __base__=_Base,
    **{k: (_review_model(k), Field(description=GUIDE[k])) for k in WEAK_FIELDS})


@dataclass
class SecondPassResult:
    fields: dict[str, dict]                 # only fields that passed validation
    reasoning: dict[str, str]
    status: str
    attempts: int
    cost_usd: float
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    events: list = field(default_factory=list)


def _user_message(text: str) -> str:
    guide = "\n".join(f"- {k} ({FIELDS_BY_KEY[k].ftype.value}): {GUIDE[k]}" for k in WEAK_FIELDS)
    return f"Fields to extract:\n{guide}\n\n<contract>\n{text}\n</contract>"


def review(text: str, model: str) -> SecondPassResult:
    s = get_settings()
    call = ex._Call(model, ReviewSchema)
    specs = [FIELDS_BY_KEY[k] for k in WEAK_FIELDS]
    outs = []
    for chunk in ex._chunks(text, s.max_chars_per_call, s.chunk_overlap_chars):
        outs.append(ex._extract_one(chunk, call, s.max_repair_attempts, system=SYSTEM_PROMPT,
                                    user=_user_message(chunk), schema=ReviewSchema, specs=specs,
                                    model_for=_review_model))
    reasoning = {k: " ".join(o[0][k].pop("reasoning", "") for o in outs).strip() for k in WEAK_FIELDS}
    rec = outs[0][0] if len(outs) == 1 else ex._merge([o[0] for o in outs], specs)
    salvaged = {e.field for e in call.events if e.stage == "salvage"}
    statuses = {o[1] for o in outs}
    status = next(x for x in ("partial", "repaired", "valid_first_pass") if x in statuses)
    return SecondPassResult(
        fields={k: rec[k] for k in WEAK_FIELDS if k not in salvaged}, reasoning=reasoning,
        status=status, attempts=max(o[2] for o in outs), cost_usd=call.cost, latency_s=call.latency,
        prompt_tokens=call.pt, completion_tokens=call.ct, events=call.events)


def merge(first: dict, second: dict[str, dict]) -> dict:
    """Second-pass answers replace first-pass answers for the weak fields."""
    return {**first, **second}


__all__ = ["SECOND_PASS_VERSION", "WEAK_FIELDS", "SecondPassResult", "merge", "review"]
