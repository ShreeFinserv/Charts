#!/usr/bin/env python3
"""Step 1 — ingest the NIFTY 500 universe into DuckDB.

Usage:
    python scripts/01_ingest.py                 # real data via yfinance
    python scripts/01_ingest.py --synthetic     # simulated data (offline dev)
    python scripts/01_ingest.py --limit 25      # small universe, quick test

CHECKPOINT 1 verification (after a real ingest):
    python -c "import duckdb; print(duckdb.connect('data/bhav.duckdb').execute(\"SELECT date, close FROM prices WHERE symbol='RELIANCE' ORDER BY date DESC LIMIT 5\").fetchdf())"
Compare those closes against RELIANCE (NSE) on Google Finance.
"""

import argparse
import logging

import _path  # noqa: F401
from bhav.ingest import ingest

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="generate simulated data instead of downloading "
                         "(for offline development; loudly labeled)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only ingest the first N universe symbols")
    args = ap.parse_args()

    if args.synthetic:
        print("=" * 70)
        print("SYNTHETIC MODE: prices are SIMULATED, not real market data.")
        print("Run without --synthetic on a machine with Yahoo Finance access")
        print("to load real NSE history.")
        print("=" * 70)

    s = ingest(synthetic=args.synthetic, limit=args.limit)

    print("\n=== CHECKPOINT 1 SUMMARY " + "=" * 45)
    print(f"  data source      : {'SYNTHETIC (simulated)' if s['synthetic'] else 'yfinance (real)'}")
    print(f"  symbols loaded   : {s['n_symbols']}")
    print(f"  date range       : {s['first_date']} .. {s['last_date']}")
    print(f"  total rows       : {s['total_rows']:,}")
    print(f"  delivery data    : {'available' if s['delivery_available'] else 'DISABLED (NSE unreachable; delivery_pct=NULL)'}")
    print("=" * 70)
    print("\nVerify RELIANCE's last 5 closes against Google Finance with:")
    print('  python -c "import duckdb; print(duckdb.connect(\'data/bhav.duckdb\')'
          '.execute(\\"SELECT date, close FROM prices WHERE symbol=\'RELIANCE\' '
          'ORDER BY date DESC LIMIT 5\\").fetchdf())"')


if __name__ == "__main__":
    main()
