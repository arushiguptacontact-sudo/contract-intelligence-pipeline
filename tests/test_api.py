"""API smoke test with the LLM mocked out (no network, no spend)."""
import io

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from contractiq.extraction import extract as ex
from contractiq.extraction.llm import LLMResult
from contractiq.schema.contract import FIELDS, empty_field


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CIQ_DB_PATH", str(tmp_path / "t.duckdb"))
    monkeypatch.setenv("CIQ_CACHE_OFF", "1")
    from contractiq import config
    config.get_settings.cache_clear()
    monkeypatch.setattr(config.Settings, "cache_dir", property(lambda s: tmp_path / "cache"))
    from contractiq.api import main
    main.store.cache_clear()

    import json
    rec = {f.key: empty_field(f) for f in FIELDS}
    rec["parties"] = {"names": ["Acme Corp", "Beta LLC"], "excerpts": []}
    rec["governing_law"] = {"value": "New York", "excerpts": ["laws of the State of New York"]}
    bad = dict(rec, agreement_date={"value": "05/08/2014", "excerpts": []})
    replies = iter([json.dumps(bad), json.dumps(rec)])  # first invalid -> repair loop
    monkeypatch.setattr(ex.llm, "chat", lambda *a, **k: LLMResult(
        content=next(replies), model="mock", prompt_tokens=10, completion_tokens=10,
        cost_usd=0.001, raw={"finish_reason": "stop"}))

    from contractiq.parsing.base import ParsedDoc
    text = "This Agreement is governed by the laws of the State of New York. " * 5

    class FakeParser:
        texts = {"pypdf": text, "multimodal": text}

        def __init__(self, name):
            self.name = name

        def parse(self, path):
            return ParsedDoc(self.name, self.texts[self.name], 1, 0.01)
    monkeypatch.setattr(main, "get_parser", FakeParser)
    c = TestClient(main.app)
    c.parser_texts = FakeParser.texts
    return c


def _pdf() -> bytes:
    w = PdfWriter()
    w.add_blank_page(612, 792)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_healthz(client):
    assert client.get("/healthz").json()["ok"]


def test_extract_repairs_invalid_date(client):
    r = client.post("/extract?model=mock/model", files={"file": ("c.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["parser"] == "auto" and body["parser_used"] == "pypdf"
    assert body["status"] == "repaired" and body["attempts"] == 2
    assert any(e["stage"] == "pydantic" and e["field"] == "agreement_date"
               for e in body["validation_events"])
    assert body["record"]["governing_law"]["value"] == "New York"
    assert "governing_law" not in body["ungrounded_fields"]
    got = client.get(f"/documents/{body['run_id']}")
    assert got.status_code == 200 and got.json()["status"] == "repaired"


def test_rejects_non_pdf(client):
    r = client.post("/extract", files={"file": ("c.txt", b"hi", "text/plain")})
    assert r.status_code == 415


def test_scanned_upload_uses_multimodal(client):
    client.parser_texts["pypdf"] = "[page 1]\n"
    r = client.post("/extract?model=mock/model", files={"file": ("c.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["parser_used"] == "multimodal"


@pytest.mark.parametrize("parser", ["pypdf", "auto"])
def test_unreadable_upload_is_rejected(client, parser):
    client.parser_texts.update(pypdf="[page 1]\n", multimodal="[page 1]\n")
    r = client.post(f"/extract?parser={parser}&model=mock/model",
                    files={"file": ("c.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 422 and "no usable text" in r.json()["detail"]
