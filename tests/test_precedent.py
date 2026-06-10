"""Acceptance criterion 5: every outcomes table comes with a random baseline."""

import duckdb
import pandas as pd

from bhav.precedent import (
    ADJACENT_EXCLUDE, OUTCOME_WINDOW, find_precedents, outcomes,
    precedent_report, random_baseline,
)
from bhav.report import build_report


def _query_point(small_db):
    con = duckdb.connect(str(small_db), read_only=True)
    sym, date = con.execute(
        """
        SELECT symbol, date FROM fingerprints WHERE symbol='RELIANCE'
        ORDER BY date LIMIT 1 OFFSET 200
        """
    ).fetchone()
    con.close()
    return sym, str(date)


def test_find_precedents_exclusions(small_db):
    sym, date = _query_point(small_db)
    m = find_precedents(sym, date, k=50, db_path=str(small_db))
    assert len(m) == 50
    assert (m["similarity"] <= 1.0001).all()
    # No match inside the adjacent-date exclusion window.
    qd = pd.Timestamp(date)
    gap_days = (pd.to_datetime(m["date"]) - qd).dt.days.abs()
    assert (gap_days >= ADJACENT_EXCLUDE).all()  # calendar gap >= session gap


def test_baseline_always_computed(small_db):
    sym, date = _query_point(small_db)
    rep = precedent_report(sym, date, k=50, db_path=str(small_db))
    assert "baseline" in rep and "outcomes" in rep
    for block in (rep["outcomes"], rep["baseline"]):
        for h in ("h5", "h10", "h21"):
            assert {"median", "q1", "q3", "pct_positive"} <= set(block[h])
        assert "worst_decile_dd" in block
    assert rep["baseline"]["n"] > 0


def test_situation_report_contract(small_db):
    sym, date = _query_point(small_db)
    rep = build_report(sym, date, k=50, db_path=str(small_db))
    for key in ("symbol", "date", "state", "headline_facts", "who",
                "unusualness", "precedents", "invalidation"):
        assert key in rep, key
    assert rep["precedents"]["baseline"], "baseline must accompany outcomes"
    assert isinstance(rep["invalidation"]["level"], float)
    assert all(f["plain"] for f in rep["headline_facts"])


def test_outcome_window_observable(small_db):
    base = random_baseline(k=200, db_path=str(small_db))
    agg = outcomes(base, db_path=str(small_db))
    # Every sampled point had a fully observable +21 window.
    assert agg["n"] == len(base) > 0
    assert OUTCOME_WINDOW == 21
