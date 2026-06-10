#!/usr/bin/env python3
"""Step 2 — build all 48-dim fingerprints + normalized search matrix.

CHECKPOINT 2: prints total fingerprints, a NaN audit per feature (counts of
NaNs encountered before fill — must be ~0 after warm-up), the most recent
RELIANCE fingerprint with plain-English labels, and the lookahead test result.
"""

import logging
import subprocess
import sys
import time

import _path  # noqa: F401
import duckdb

from bhav import DB_PATH
from bhav.features import FEATURES, FEATURE_LABELS, build_fingerprints

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    t0 = time.time()
    s = build_fingerprints()
    dt = time.time() - t0

    print("\n=== CHECKPOINT 2 SUMMARY " + "=" * 45)
    print(f"  fingerprints computed : {s['n_fingerprints']:,} "
          f"({s['n_symbols']} symbols) in {dt:,.0f}s")
    print(f"  delivery features     : "
          f"{'enabled' if s['delivery_available'] else 'disabled (set to 0, flag recorded)'}")

    nan_total = sum(s["nan_audit"].values())
    print(f"\n  NaN audit (pre-fill counts after 252-session warm-up; total={nan_total:,}):")
    for feat in FEATURES:
        n = s["nan_audit"][feat]
        if n:
            print(f"    {feat:<26} {n:>8,}  "
                  f"({100 * n / s['n_fingerprints']:.3f}%)")
    if nan_total == 0:
        print("    all 48 features: 0 NaNs")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    sym = "RELIANCE"
    row = con.execute(
        "SELECT * FROM fingerprints WHERE symbol=? ORDER BY date DESC LIMIT 1",
        [sym],
    ).fetchdf()
    if row.empty:
        sym = con.execute("SELECT symbol FROM fingerprints LIMIT 1").fetchone()[0]
        row = con.execute(
            "SELECT * FROM fingerprints WHERE symbol=? ORDER BY date DESC LIMIT 1",
            [sym],
        ).fetchdf()
    con.close()
    r = row.iloc[0]
    print(f"\n  Most recent fingerprint: {sym} on {str(r['date'])[:10]}")
    for f in FEATURES:
        print(f"    {f:<26} {r[f]:>10.4f}  {FEATURE_LABELS[f]}")

    print("\n  Lookahead unit test:")
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_lookahead.py", "-q"],
        capture_output=True, text=True,
    )
    print("    " + (res.stdout.strip().splitlines()[-1] if res.stdout else res.stderr))
    print("=" * 70)


if __name__ == "__main__":
    main()
