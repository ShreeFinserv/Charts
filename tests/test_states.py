import duckdb

from bhav.states import STATES


def test_every_fingerprint_has_exactly_one_state(small_db):
    con = duckdb.connect(str(small_db), read_only=True)
    n_fp = con.execute("SELECT count(*) FROM fingerprints").fetchone()[0]
    n_st = con.execute("SELECT count(*) FROM states").fetchone()[0]
    assert n_fp == n_st

    seen = {r[0] for r in con.execute("SELECT DISTINCT state FROM states").fetchall()}
    assert seen <= set(STATES)

    lo, hi = con.execute(
        "SELECT min(confidence), max(confidence) FROM states"
    ).fetchone()
    con.close()
    assert 0 <= lo and hi <= 100
