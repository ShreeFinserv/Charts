# BHAV — Phase 1: The Precedent Engine

## Purpose

BHAV is a market comprehension engine for NSE stocks. Phase 1 is the
foundation: given any (symbol, date), compute a 48-dimension numerical
"fingerprint" of recent behavior, search ~10 years of history across the
NIFTY 500 universe for the most similar past moments, and report the
distribution of what happened next — always next to a random baseline.
Output is a JSON "Situation Report" per (symbol, date). No UI, no AI text
in Phase 1.

## Hard rules (non-negotiable)

1. **No buy/sell recommendation language anywhere** — not in code, comments,
   strings, or output. All output is historical statistics and descriptions
   of current behavior. This is an education/analytics product.
2. **Zero lookahead** — every feature for date D must be computable using
   only data available on or before D. There is a test that corrupts future
   data and asserts past fingerprints are unchanged
   (`tests/test_lookahead.py`). Keep it passing.
3. **Every outcomes table must be shown next to its random baseline**, so
   the engine never implies edge that is actually market drift.

## Stack

- Python 3.11+, pandas, numpy, duckdb, yfinance, fastapi, pytest
- Storage: single DuckDB file `data/bhav.duckdb`
- Similarity search: brute-force numpy cosine similarity over a z-scored
  float32 matrix (~1.2M rows x 48 dims). No FAISS / vector DB in Phase 1.

## Layout

```
data/                  # duckdb file, search matrix, raw downloads (gitignored);
                       # universe_nifty500.csv is checked in
src/bhav/
  ingest.py            # data download + load (yfinance; synthetic mode for offline dev)
  features.py          # 48-dim fingerprint computation
  states.py            # behavior state classification (COILING, BREAKOUT, ...)
  precedent.py         # cosine similarity search + outcome stats + baseline
  report.py            # builds the Situation Report JSON
  api.py               # tiny FastAPI app (GET /report/{symbol}[/{date}], /health)
tests/
scripts/               # runnable entry points, one per step (01..05)
```

## Notes

- The NIFTY 500 universe is a hardcoded CSV (`data/universe_nifty500.csv`)
  with survivorship bias — acceptable for Phase 1.
- Synthetic data mode (`scripts/01_ingest.py --synthetic`) exists because
  some environments cannot reach Yahoo Finance / NSE. It is loudly labeled;
  the `meta` table records the data source.
- Out of scope for Phase 1: live/intraday data, websockets, LLM narration,
  charts/frontend, accounts, alerts, options/futures, non-NSE markets.
