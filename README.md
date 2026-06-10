# BHAV — Phase 1: The Precedent Engine

Given any NSE stock on any date, BHAV converts that moment into a 48-dimension
numerical fingerprint of its recent behavior, searches ~10 years of history
across the NIFTY 500 universe for the most similar past moments, and reports
the distribution of what happened next — always shown next to a random
baseline so the numbers are read against ordinary market drift.

Everything produced here is historical statistics and descriptions of current
behavior. Nothing in this project recommends a transaction, and every feature
is computed with zero lookahead (only data on or before date D describes
date D — enforced by a test).

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

## The five run commands (in order)

### 1. Ingest — `python scripts/01_ingest.py`

Downloads 10 years of daily OHLCV for the NIFTY 500 universe
(`data/universe_nifty500.csv`, survivorship-biased current list) via yfinance
into `data/bhav.duckdb`. Retries with backoff, polite rate limiting, and
resume (re-running skips already-loaded symbols). Symbols with under 3 years
of history are dropped. NSE delivery data gets one polite probe; if NSE
blocks it (it usually does), delivery features are disabled and logged.

Good output: ~400–500 symbols, ~10-year date range, on the order of 1M rows.
Verify RELIANCE's last closes against Google Finance:

```bash
python -c "import duckdb; print(duckdb.connect('data/bhav.duckdb').execute(\"SELECT date, close FROM prices WHERE symbol='RELIANCE' ORDER BY date DESC LIMIT 5\").fetchdf())"
```

No market-data access on this machine? `python scripts/01_ingest.py
--synthetic` generates clearly-labeled simulated data so the rest of the
pipeline can be developed and tested offline.

### 2. Fingerprints — `python scripts/02_features.py`

Computes the 48-dim fingerprint for every (symbol, date) with ≥252 prior
sessions, stores raw values in the `fingerprints` table, and writes the
z-scored (clipped ±5) float32 search matrix + index to `data/`.

Good output: ~1M+ fingerprints in a few minutes, NaN audit showing 0 for all
48 features, the latest RELIANCE fingerprint printed with plain-English
labels, and the lookahead test passing.

### 3. States — `python scripts/03_states.py [SYMBOL YYYY-MM]`

Classifies every fingerprint into one behavior state (COILING, BREAKOUT,
BREAKDOWN, TRENDING_UP/DOWN, PANIC, EXHAUSTION, SLEEPING, DRIFTING) with a
0–100 confidence.

Good output: frequencies roughly near targets (each within ±50%), and the
famous-events audit — bank stocks in March 2020 dominated by PANIC/BREAKDOWN,
a flat HDFCBANK period showing SLEEPING/DRIFTING. Pass a symbol and month to
audit a breakout you know, e.g. `python scripts/03_states.py SUZLON 2024-06`.
Thresholds live at the top of `src/bhav/states.py`; re-check frequencies
after the first real-data ingest.

### 4. Precedents — `python scripts/04_precedent.py RELIANCE 2024-01-15`

Cosine-similarity search over all history (excluding fingerprints within 21
sessions of the query date, anything whose +21-session outcome window isn't
fully observable, and the query symbol's own ±63-session neighborhood).

Good output: search in well under 2 seconds (warm), top-10 matches whose
states "rhyme" with the query, an outcome distribution table, and the random
baseline table directly beside it.

### 5. Serve — `python scripts/05_serve.py`

Then open <http://localhost:8000/report/RELIANCE> — a fully populated
Situation Report JSON (state, headline facts, who/unusualness blocks,
precedent outcomes + baseline, invalidation level). Also
`/report/{symbol}/{date}` and `/health`. Nothing else — no auth, no UI.

## Tests

```bash
pytest
```

Covers: zero-lookahead (corrupting future data leaves past fingerprints
unchanged), 48-dim completeness and no NaNs after warm-up, one state per
fingerprint, precedent exclusion rules, mandatory baseline next to every
outcomes table, the Situation Report contract, and a scan that no
recommendation language exists in code or output.

## Phase 1 boundaries

No live/intraday data, no LLM narration, no frontend, no accounts, no
alerts, no derivatives, no non-NSE markets. The Situation Report JSON is the
contract later phases consume.
