#!/usr/bin/env python3
"""Step 4 — precedent search demo.

Usage: python scripts/04_precedent.py RELIANCE 2024-01-15

CHECKPOINT 4: prints the top 10 most similar historical moments (symbol,
date, similarity, that stock's state at the time), the outcome distribution,
and the random-baseline table beside it. Should complete the search in < 2s.
"""

import sys
import time

import _path  # noqa: F401
import duckdb

from bhav import DB_PATH
from bhav.precedent import find_precedents, outcomes, random_baseline

USAGE = "usage: python scripts/04_precedent.py SYMBOL YYYY-MM-DD [k]"


def fmt_outcomes(title: str, agg: dict) -> list[str]:
    lines = [f"  {title} (n={agg['n']})",
             f"    {'horizon':<9} {'median':>8} {'q1':>8} {'q3':>8} {'% pos':>7}"]
    for h in (5, 10, 21):
        o = agg[f"h{h}"]
        lines.append(
            f"    +{h:<2} sess  {o['median']:>+8.2%} {o['q1']:>+8.2%} "
            f"{o['q3']:>+8.2%} {o['pct_positive']:>7.0%}"
        )
    lines.append(f"    worst-decile drawdown within +21: {agg['worst_decile_dd']:+.2%}")
    return lines


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(USAGE)
    symbol, date = sys.argv[1].upper(), sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 500

    t0 = time.time()
    matches = find_precedents(symbol, date, k=k)
    t_search = time.time() - t0

    con = duckdb.connect(str(DB_PATH), read_only=True)
    top = matches.head(10).copy()
    states = con.execute(
        "SELECT symbol, date, state FROM states"
    ).fetchdf()
    con.close()
    states["date"] = states["date"].astype(str)
    top["date"] = top["date"].astype(str)
    top = top.merge(states, on=["symbol", "date"], how="left")

    print(f"\n=== CHECKPOINT 4: precedents for {symbol} on {date} "
          f"(search {t_search:.2f}s) ===")
    print(f"\n  Top 10 most similar historical moments (of k={len(matches)}):")
    print(f"    {'symbol':<14} {'date':<12} {'similarity':>10}  state")
    for r in top.itertuples():
        print(f"    {r.symbol:<14} {r.date:<12} {r.similarity:>10.4f}  "
              f"{r.state or '?'}")

    agg = outcomes(matches)
    base = outcomes(random_baseline(k=k))
    print()
    for line in fmt_outcomes("PRECEDENT outcomes", agg):
        print(line)
    print()
    for line in fmt_outcomes("RANDOM BASELINE (same period — read precedent "
                             "stats against this)", base):
        print(line)
    print("\n  Reminder: historical statistics only; not a recommendation.")


if __name__ == "__main__":
    main()
