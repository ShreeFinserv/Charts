"""Acceptance criterion 1: zero lookahead.

Corrupting every price/volume strictly AFTER a cutoff date must not change
any fingerprint dated on or before the cutoff.
"""

import numpy as np
import pandas as pd

from bhav.features import FEATURES, build_fingerprints
from conftest import make_db

CUTOFF = pd.Timestamp("2021-06-30").date()


def _fingerprints_upto(db_path, cutoff):
    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute(
        "SELECT * FROM fingerprints WHERE date <= ? ORDER BY symbol, date",
        [cutoff],
    ).fetchdf()
    con.close()
    return df


def test_corrupting_future_does_not_change_past(tmp_path, small_prices):
    db_a = tmp_path / "a.duckdb"
    make_db(db_a, small_prices)
    build_fingerprints(db_a)
    fp_a = _fingerprints_upto(db_a, CUTOFF)
    assert len(fp_a) > 1000

    corrupted = small_prices.copy()
    future = pd.to_datetime(corrupted["date"]).dt.date > CUTOFF
    assert future.any()
    rng = np.random.default_rng(0)
    for col in ("open", "high", "low", "close"):
        corrupted.loc[future, col] *= rng.uniform(0.5, 2.0, future.sum())
    corrupted.loc[future, "volume"] = (
        corrupted.loc[future, "volume"] * 7 + 12345
    )

    db_b = tmp_path / "b.duckdb"
    make_db(db_b, corrupted)
    build_fingerprints(db_b)
    fp_b = _fingerprints_upto(db_b, CUTOFF)

    assert len(fp_a) == len(fp_b)
    pd.testing.assert_frame_equal(
        fp_a.reset_index(drop=True), fp_b.reset_index(drop=True),
        check_exact=False, atol=1e-12,
    )
    # And nothing degenerate: features actually vary before the cutoff.
    assert fp_a[FEATURES].std().sum() > 0
