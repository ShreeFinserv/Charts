import duckdb

from bhav import WARMUP_SESSIONS
from bhav.features import FEATURE_LABELS, FEATURES


def test_48_dimensions():
    assert len(FEATURES) == 48
    assert set(FEATURE_LABELS) == set(FEATURES)


def test_no_nans_and_warmup(small_db):
    con = duckdb.connect(str(small_db), read_only=True)
    n = con.execute("SELECT count(*) FROM fingerprints").fetchone()[0]
    assert n > 5000
    null_checks = " + ".join(
        f"sum(CASE WHEN {f} IS NULL THEN 1 ELSE 0 END)" for f in FEATURES
    )
    assert con.execute(f"SELECT {null_checks} FROM fingerprints").fetchone()[0] == 0

    # Every fingerprint has >= 252 prior sessions of price history.
    min_prior = con.execute(
        """
        SELECT min(prior) FROM (
            SELECT (SELECT count(*) FROM prices p
                    WHERE p.symbol=f.symbol AND p.date < f.date) AS prior
            FROM (SELECT symbol, min(date) AS date FROM fingerprints
                  GROUP BY symbol) f
        )
        """
    ).fetchone()[0]
    con.close()
    assert min_prior >= WARMUP_SESSIONS
