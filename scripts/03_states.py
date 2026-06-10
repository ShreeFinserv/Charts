#!/usr/bin/env python3
"""Step 3 — classify behavior states.

CHECKPOINT 3: prints global state frequencies vs targets, and a famous-events
audit: (a) NIFTY bank stocks in March 2020 (expect PANIC dominant on real
data), (b) an optional founder-named symbol/month, (c) HDFCBANK in a known
flat period (expect SLEEPING/DRIFTING on real data).

Usage:
    python scripts/03_states.py [AUDIT_SYMBOL AUDIT_MONTH]   # e.g. SUZLON 2024-06
"""

import logging
import sys

import _path  # noqa: F401
import duckdb

from bhav import DB_PATH
from bhav.states import build_states

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

TARGETS = {
    "COILING": 8, "BREAKOUT": 5, "BREAKDOWN": 5, "TRENDING_UP": 15,
    "TRENDING_DOWN": 15, "PANIC": 3, "EXHAUSTION": 5, "SLEEPING": 12,
    "DRIFTING": 32,
}


def audit(con: duckdb.DuckDBPyConnection, label: str, symbols: list[str],
          month: str) -> None:
    print(f"\n  {label}")
    df = con.execute(
        """
        SELECT symbol, state, count(*) AS days
        FROM states
        WHERE symbol IN (SELECT unnest(?::VARCHAR[]))
          AND strftime(date, '%Y-%m') = ?
        GROUP BY symbol, state ORDER BY symbol, days DESC
        """,
        [symbols, month],
    ).fetchdf()
    if df.empty:
        print(f"    (no state rows for {symbols} in {month})")
        return
    for sym, g in df.groupby("symbol"):
        parts = ", ".join(f"{r.state} x{r.days}" for r in g.itertuples())
        print(f"    {sym:<12} {month}: {parts}")


def main() -> None:
    s = build_states()

    print("\n=== CHECKPOINT 3 SUMMARY " + "=" * 45)
    print(f"  rows classified : {s['n_rows']:,}")
    print(f"\n  {'state':<14} {'actual %':>9} {'target %':>9}")
    for st, tgt in TARGETS.items():
        actual = s["frequencies_pct"].get(st, 0.0)
        print(f"  {st:<14} {actual:>8.2f} {tgt:>9}")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    src = (con.execute("SELECT value FROM meta WHERE key='data_source'")
           .fetchone() or ("?",))[0]
    if src == "synthetic":
        print("\n  NOTE: SYNTHETIC data — famous-events audit reflects the")
        print("  simulated March-2020 crash, not real market history.")

    print("\n  Famous events audit:")
    audit(con, "(a) Bank stocks, March 2020 (expect PANIC dominant):",
          ["HDFCBANK", "ICICIBANK", "AXISBANK", "SBIN", "KOTAKBANK"], "2020-03")
    if len(sys.argv) >= 3:
        audit(con, f"(b) Founder-named event: {sys.argv[1]} {sys.argv[2]}",
              [sys.argv[1].upper()], sys.argv[2])
    else:
        print("\n  (b) pass a symbol+month to audit a known breakout, e.g.:")
        print("      python scripts/03_states.py SUZLON 2024-06")
    audit(con, "(c) HDFCBANK flat period (expect SLEEPING/DRIFTING):",
          ["HDFCBANK"], "2019-08")
    con.close()
    print("=" * 70)


if __name__ == "__main__":
    main()
