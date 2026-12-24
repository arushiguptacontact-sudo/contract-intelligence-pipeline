"""Second pass: focused re-read of the weak fields, merged into the first-pass record."""
import json

import pytest

from contractiq import pipeline
from contractiq.extraction import extract as ex
from contractiq.extraction import second_pass as sp
from contractiq.extraction.llm import LLMResult
from contractiq.schema.contract import FIELDS, FIELDS_BY_KEY, empty_field

TEXT = "Supplier shall not sell competing products during the term. The term ends on 31 May 2027."


def answers(**over):
    out = {k: {"reasoning": "Nothing found.", **empty_field(FIELDS_BY_KEY[k])} for k in sp.WEAK_FIELDS}
    out["non_compete"] = {"reasoning": "Section 1 bars competing products.", "present": True,
                          "excerpts": ["Supplier shall not sell competing products"]}
    out["expiration_date"] = {"reasoning": "Stated.", "value": "2027-05-31", "excerpts": []}
    return {**out, **over}


@pytest.fixture
def llm(monkeypatch):
    """Queue of replies; records the requests."""
    calls, replies = [], []

    def chat(model, messages, **kw):
        calls.append((messages, kw))
        return LLMResult(json.dumps(replies.pop(0)), model, 10, 5, 0.001, 1.0, raw={"finish_reason": "stop"})
    monkeypatch.setattr(ex.llm, "chat", chat)
    return calls, replies


def test_schema_asks_for_reasoning_before_the_answer():
    defs = ex.response_format(sp.ReviewSchema)["json_schema"]["schema"]["$defs"]
    assert all(list(d["properties"])[0] == "reasoning" for d in defs.values())


def test_review_returns_only_weak_fields_without_reasoning(llm):
    calls, replies = llm
    replies.append(answers())
    r = sp.review(TEXT, "m")
    assert set(r.fields) == set(sp.WEAK_FIELDS) and r.status == "valid_first_pass"
    assert r.fields["non_compete"] == {"present": True, "excerpts": ["Supplier shall not sell competing products"]}
    assert "Section 1" in r.reasoning["non_compete"]
    assert sp.GUIDE["non_compete"] in calls[0][0][1]["content"]


def test_invalid_answer_is_repaired(llm):
    calls, replies = llm
    bad = {"reasoning": "x", "value": "31 May 2027", "excerpts": []}
    replies += [answers(expiration_date=bad), answers()]
    r = sp.review(TEXT, "m")
    assert r.status == "repaired" and r.fields["expiration_date"]["value"] == "2027-05-31"


def test_unrepairable_field_keeps_first_pass_value(llm):
    calls, replies = llm
    replies += [answers(expiration_date={"reasoning": "x", "value": "soon", "excerpts": []})] * 3
    r = sp.review(TEXT, "m")
    assert r.status == "partial" and "expiration_date" not in r.fields
    first = {"expiration_date": {"value": "2027", "excerpts": []}, "parties": {"names": ["A", "B"], "excerpts": []}}
    merged = sp.merge(first, r.fields)
    assert merged["expiration_date"]["value"] == "2027" and merged["parties"]["names"] == ["A", "B"]


def test_process_text_merges_costs_and_rechecks_quotes(llm, monkeypatch):
    calls, replies = llm
    monkeypatch.setattr(pipeline, "setup_tracing", lambda: None)
    rec = {f.key: empty_field(f) for f in FIELDS}
    rec["parties"] = {"names": ["A", "B"], "excerpts": []}
    rec["non_compete"] = {"present": True, "excerpts": ["words that are not in the contract at all"]}
    replies += [rec, answers()]
    res = pipeline.process_text(TEXT, "m", second_pass=True)
    assert res.second_pass_version == sp.SECOND_PASS_VERSION and res.cost_usd == pytest.approx(0.002)
    assert res.record["non_compete"]["excerpts"] == ["Supplier shall not sell competing products"]
    assert res.ungrounded == {} and not any(e.stage == "grounding" for e in res.events)
