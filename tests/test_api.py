"""API smoke test with the LLM mocked out (no network, no spend)."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader, PdfWriter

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
    r = client.post("/extract?second_pass=false&model=mock/model", files={"file": ("c.pdf", _pdf(), "application/pdf")})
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
    r = client.post("/extract?second_pass=false&model=mock/model", files={"file": ("c.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 200, r.text
    assert r.json()["parser_used"] == "multimodal"


@pytest.mark.parametrize("parser", ["pypdf", "auto"])
def test_unreadable_upload_is_rejected(client, parser):
    client.parser_texts.update(pypdf="[page 1]\n", multimodal="[page 1]\n")
    r = client.post(f"/extract?second_pass=false&parser={parser}&model=mock/model",
                    files={"file": ("c.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 422 and "no usable text" in r.json()["detail"]


def _jpg(color="white") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (600, 800), color).save(buf, "JPEG")
    return buf.getvalue()


def test_page_photos_become_one_pdf(client, monkeypatch):
    from contractiq.api import main
    seen = []
    real = main.parse_document
    monkeypatch.setattr(main, "parse_document",
                        lambda n, path, get: seen.append(len(PdfReader(path).pages)) or real(n, path, get))
    r = client.post("/extract?second_pass=false&model=mock/model", files=[
        ("file", ("1.jpg", _jpg(), "image/jpeg")), ("file", ("2.jpg", _jpg("grey"), "image/jpeg"))])
    assert r.status_code == 200, r.text
    assert seen == [2]


@pytest.mark.parametrize("files,code", [
    ([("file", ("a.pdf", b"x", "application/pdf")), ("file", ("b.jpg", b"x", "image/jpeg"))], 415),
    ([("file", ("broken.jpg", b"not an image", "image/jpeg"))], 422),
])
def test_bad_uploads(client, files, code):
    assert client.post("/extract", files=files).status_code == code


def test_upload_size_limit(client, monkeypatch):
    from contractiq.api import main
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
    r = client.post("/extract", files={"file": ("c.pdf", _pdf(), "application/pdf")})
    assert r.status_code == 413


def test_failed_second_pass_keeps_the_first_pass(client):
    # The mock has only two replies, both used by the first pass, so the second pass errors.
    r = client.post("/extract?model=mock/model", files={"file": ("c.pdf", _pdf(), "application/pdf")})
    body = r.json()
    assert r.status_code == 200 and body["second_pass"] is False
    assert body["record"]["governing_law"]["value"] == "New York"
    assert any(e["stage"] == "second_pass_failed" for e in body["validation_events"])


def test_reviews_measure_accuracy(client):
    run = client.post("/extract?second_pass=false&model=mock/model",
                      files={"file": ("c.pdf", _pdf(), "application/pdf")}).json()["run_id"]
    url = f"/documents/{run}/review"
    assert client.get("/reviews").json() == {"documents": 0, "checked": 0, "correct": 0, "by_field": []}
    client.put(url, json={"field": "parties", "correct": True})
    client.put(url, json={"field": "governing_law", "correct": True})
    client.put(url, json={"field": "governing_law", "correct": False})  # changed their mind
    client.put(url, json={"field": "non_compete", "correct": True})
    client.put(url, json={"field": "non_compete", "correct": None})     # cleared
    got = client.get("/reviews").json()
    assert (got["documents"], got["checked"], got["correct"]) == (1, 2, 1)
    assert client.put(url, json={"field": "nope", "correct": True}).status_code == 422
    assert client.put("/documents/zzz/review", json={"field": "parties", "correct": True}).status_code == 404


def test_ui_and_options(client):
    assert "Drop a scanned contract here" in client.get("/").text
    o = client.get("/options").json()
    assert o["parsers"][0] == "auto" and len(o["fields"]) == 41
    assert sum(f["weak"] for f in o["fields"]) == 8
