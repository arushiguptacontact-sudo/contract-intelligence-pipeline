from contractiq.eval.oracle import gold_record
from contractiq.eval.score import aggregate, score_document


def _by_field(scores):
    return {s.field: s for s in scores}


def test_oracle_is_perfect(doc):
    scores = score_document(doc, gold_record(doc))
    assert sum(s.fp + s.fn for s in scores) == 0


def test_wrong_value_is_fp_and_fn(doc):
    rec = gold_record(doc)
    rec["governing_law"] = {"value": "Delaware", "excerpts": []}
    s = _by_field(score_document(doc, rec))["governing_law"]
    assert (s.tp, s.fp, s.fn) == (0, 1, 1)


def test_clause_false_positive(doc):
    rec = gold_record(doc)
    rec["audit_rights"] = {"present": True, "excerpts": ["may audit"]}
    s = _by_field(score_document(doc, rec))["audit_rights"]
    assert (s.tp, s.fp, s.fn) == (0, 1, 0)


def test_missing_clause_is_fn(doc):
    rec = gold_record(doc)
    rec["anti_assignment"] = {"present": False, "excerpts": []}
    s = _by_field(score_document(doc, rec))["anti_assignment"]
    assert (s.tp, s.fp, s.fn) == (0, 0, 1)


def test_evidence_jaccard(doc):
    rec = gold_record(doc)
    rec["anti_assignment"] = {"present": True,
                              "excerpts": ["Licensee may not assign this Agreement without consent"]}
    s = _by_field(score_document(doc, rec))["anti_assignment"]
    assert s.ev_pred_hit == 1 and s.ev_gold_hit == 1


def test_aggregate_by_type(doc):
    agg = aggregate(score_document(doc, gold_record(doc)), ["field_type"])
    assert set(agg.field_type) == {"clause", "date", "duration", "entity", "jurisdiction"}
