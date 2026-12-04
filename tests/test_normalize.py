from contractiq.eval import normalize as N


def test_gold_dates():
    assert N.parse_gold_date("5/8/14") == (2014, 5, 8)
    assert N.parse_gold_date("1/1/98") == (1998, 1, 1)
    assert N.parse_gold_date("[]/[]/2020") == (2020, None, None)
    assert N.parse_gold_date("Perpetual") == "perpetual"


def test_date_match_respects_partial_gold():
    assert N.date_match((2020, 3, 1), (2020, None, None))
    assert not N.date_match((2019, 3, 1), (2020, None, None))
    assert not N.date_match((2020, None, None), (2020, 3, 1))


def test_durations():
    assert N.parse_gold_duration("successive 1 year") == [365]
    assert N.parse_gold_duration("6 months; 12 months") == [180, 360]
    assert N.duration_match(N.pred_duration_days(12, "months"), [365])
    assert N.duration_match(N.pred_duration_days(30, "days"), [30])
    assert not N.duration_match(N.pred_duration_days(60, "days"), [30])
    assert N.duration_match("perpetual", ["perpetual"])


def test_jurisdiction():
    assert N.jurisdiction_match("State of New York", "New York")
    assert N.jurisdiction_match("Ontario", "Ontario, Canada")
    assert not N.jurisdiction_match("California", "New York")


def test_parties():
    assert N.parse_gold_parties('Acme Inc. ("Company"); Beta LLC (the "Licensee")') == ["Acme Inc", "Beta LLC"]
    assert N.match_lists(["ACME, Inc.", "Gamma"], ["Acme Inc", "Beta LLC"]) == (1, 1, 1)


def test_grounding():
    src = N.norm_text("This Agreement shall be governed by the laws of the State of New York.")
    assert N.is_grounded("governed by the laws of the State of New York", src)
    assert not N.is_grounded("Licensee shall maintain insurance of $5,000,000", src)
