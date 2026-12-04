import pytest
from pydantic import ValidationError

from contractiq.schema.contract import (
    FIELDS, ClauseField, ContractExtraction, DateField, DurationField, PartiesField, empty_field,
)
from openai.lib._pydantic import to_strict_json_schema


def test_all_41_cuad_categories():
    assert len(FIELDS) == 41
    assert len({f.key for f in FIELDS}) == 41


def test_strict_schema_generates():
    s = to_strict_json_schema(ContractExtraction)
    assert s["additionalProperties"] is False
    assert set(s["required"]) == {f.key for f in FIELDS}


@pytest.mark.parametrize("v", ["2014-05-08", "2014-05", "2014", "perpetual", None])
def test_date_ok(v):
    DateField(value=v, excerpts=[])


@pytest.mark.parametrize("v", ["05/08/2014", "2014-02-30", "2014-13-01", "May 2014", "1492"])
def test_date_bad(v):
    with pytest.raises(ValidationError):
        DateField(value=v, excerpts=[])


def test_clause_coherence():
    with pytest.raises(ValidationError):
        ClauseField(present=True, excerpts=[])
    with pytest.raises(ValidationError):
        ClauseField(present=False, excerpts=["something"])
    ClauseField(present=True, excerpts=["x"])


def test_duration_coherence():
    DurationField(value=None, unit="perpetual", excerpts=[])
    with pytest.raises(ValidationError):
        DurationField(value=1, unit=None, excerpts=[])
    with pytest.raises(ValidationError):
        DurationField(value=-3, unit="days", excerpts=[])


def test_single_party_rejected():
    with pytest.raises(ValidationError):
        PartiesField(names=["Acme"], excerpts=[])


def test_empty_fields_validate():
    rec = {f.key: empty_field(f) for f in FIELDS}
    ContractExtraction.model_validate(rec)
