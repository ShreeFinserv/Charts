"""Step 1 — data ingestion.

Primary source: yfinance with `.NS` suffixed tickers (auto-adjusted for
splits/dividends). Optional bonus: NSE delivery percentage — NSE blocks most
automated access; we make one polite probe and disable delivery features if
it fails. We never fight anti-bot measures.

A synthetic mode exists for offline development environments that cannot
reach Yahoo Finance. Synthetic prices are simulated (geometric random walk
with regime shifts and a market-wide March-2020-style crash) and are loudly
labeled as such in logs and in the `meta` table.

The universe is the NIFTY 500 constituent list hardcoded as a CSV checked
into the repo (data/universe_nifty500.csv). NOTE: using the *current*
constituent list over 10 years of history has survivorship bias — acceptable
for Phase 1.
"""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import DB_PATH, UNIVERSE_CSV

log = logging.getLogger("bhav.ingest")

MIN_YEARS_HISTORY = 3
TRADING_DAYS_PER_YEAR = 246  # NSE typical
MIN_ROWS = MIN_YEARS_HISTORY * TRADING_DAYS_PER_YEAR

NSE_DELIVERY_PROBE_URL = (
    "https://archives.nseindia.com/archives/equities/mto/MTO_01122023.DAT"
)


def connect(db_path: Path | str = DB_PATH) -> duckdb.DuckDBPyConnection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def init_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            symbol VARCHAR NOT NULL,
            date DATE NOT NULL,
            open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
            volume BIGINT,
            delivery_pct DOUBLE,
            PRIMARY KEY (symbol, date)
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS symbols (
            symbol VARCHAR PRIMARY KEY, name VARCHAR, sector VARCHAR
        )
        """
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR)"
    )


def load_universe(path: Path | str = UNIVERSE_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    assert {"symbol", "name", "sector"} <= set(df.columns)
    return df


def probe_delivery_data(timeout: int = 10) -> bool:
    """One polite attempt at NSE delivery (MTO) data. Returns availability."""
    import requests

    try:
        resp = requests.get(
            NSE_DELIVERY_PROBE_URL,
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        ok = resp.status_code == 200 and len(resp.content) > 100
    except Exception as exc:  # noqa: BLE001
        log.info("NSE delivery probe failed: %s", exc)
        ok = False
    if not ok:
        log.warning(
            "NSE delivery data unreachable — delivery features are DISABLED. "
            "delivery_pct will be NULL; delivery fingerprint dims will be 0 "
            "with delivery_available=false."
        )
    return ok


def download_symbol_yf(
    symbol: str, years: int = 10, retries: int = 4, pause: float = 0.6
) -> pd.DataFrame | None:
    """Download daily OHLCV for one NSE symbol via yfinance (auto-adjusted)."""
    import yfinance as yf

    ticker = f"{symbol}.NS"
    start = (date.today() - timedelta(days=int(years * 365.25) + 7)).isoformat()
    for attempt in range(retries):
        try:
            df = yf.download(
                ticker,
                start=start,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if df is not None and len(df) > 0:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.reset_index()
                df.columns = [str(c).lower() for c in df.columns]
                df = df.rename(columns={"index": "date"})
                df["symbol"] = symbol
                df["delivery_pct"] = np.nan
                df = df[
                    ["symbol", "date", "open", "high", "low", "close", "volume",
                     "delivery_pct"]
                ].dropna(subset=["close"])
                df["date"] = pd.to_datetime(df["date"]).dt.date
                return df
        except Exception as exc:  # noqa: BLE001
            log.info("download %s attempt %d failed: %s", ticker, attempt + 1, exc)
        time.sleep(pause * (2**attempt))
    return None


# ---------------------------------------------------------------------------
# Synthetic data (offline development only — NOT real market prices)
# ---------------------------------------------------------------------------

def generate_synthetic_prices(
    symbols: list[str],
    start: str = "2016-06-13",
    end: str = "2026-06-10",
    seed: int = 42,
) -> pd.DataFrame:
    """Simulated OHLCV for offline development. LOUDLY NOT REAL DATA.

    Built to exhibit the stylized facts the state rules look for on real
    data: GARCH-style volatility clustering, Markov-switching drift regimes
    (trends), volume levels tied to the volatility regime, intraday ranges
    proportional to current vol, plus a market-wide crash injected around
    Feb-Mar 2020 so the famous-events audit has something to find. A handful
    of symbols get < 3 years of history to exercise the minimum-history
    drop rule.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n_days = len(dates)

    # Shared market factor with a 2020 crash and rebound.
    mkt_vol = 0.009
    mkt = rng.normal(0.00035, mkt_vol, n_days)
    crash = (dates >= "2020-02-20") & (dates <= "2020-03-23")
    rebound = (dates > "2020-03-23") & (dates <= "2020-06-30")
    mkt[crash] = rng.normal(-0.022, 0.035, crash.sum())
    mkt[rebound] = rng.normal(0.004, 0.02, rebound.sum())

    frames: list[pd.DataFrame] = []
    for i, sym in enumerate(symbols):
        srng = np.random.default_rng(seed + 1000 + i)
        # ~3% of symbols list late with <3y history (drop-rule exercise).
        if i % 37 == 0 and i > 0:
            start_idx = n_days - srng.integers(200, MIN_ROWS - 50)
        elif i % 11 == 0:
            start_idx = srng.integers(0, n_days // 2)
        else:
            start_idx = 0
        d = dates[start_idx:]
        nd = len(d)

        beta = srng.uniform(0.6, 1.5)
        base_vol = srng.uniform(0.008, 0.022)

        # Markov-switching drift: quiet / up-trend / down-trend regimes with
        # ~3-month average persistence.
        drift_states = np.array([0.0, srng.uniform(0.0012, 0.0028),
                                 -srng.uniform(0.0010, 0.0024)])
        switch = srng.random(nd) < 1 / 63
        regime_id = np.zeros(nd, dtype=int)
        cur = 0
        choices = srng.integers(0, 3, nd)
        for t in range(1, nd):
            if switch[t]:
                cur = choices[t]
            regime_id[t] = cur
        drift = drift_states[regime_id]

        # GARCH(1,1)-style idiosyncratic vol with clustering.
        a, b = 0.10, 0.86
        var_lr = base_vol**2
        z = srng.standard_t(6, nd) / np.sqrt(6 / 4)
        idio = np.empty(nd)
        var = var_lr
        for t in range(nd):
            sigma = np.sqrt(var)
            idio[t] = sigma * z[t]
            var = var_lr * (1 - a - b) + a * idio[t] ** 2 + b * var
        ret = drift + beta * mkt[start_idx:] + idio

        # Idiosyncratic shock episodes (results shocks, downgrades, ...):
        # a few sharp multi-day selloffs per decade per symbol.
        for _ in range(int(srng.poisson(max(1, nd / 800)))):
            t0 = int(srng.integers(60, max(61, nd - 30)))
            dur = int(srng.integers(3, 8))
            ret[t0:t0 + dur] += (
                -srng.uniform(0.02, 0.05)
                + srng.normal(0, 0.02, len(ret[t0:t0 + dur]))
            )

        sigma_path = np.abs(ret - drift) + 1e-9  # rough realized scale

        p0 = srng.uniform(40, 4000)
        close = p0 * np.exp(np.cumsum(ret))
        gap = srng.normal(0, 0.003, nd) * (1 + 2 * (np.abs(ret) > 0.03))
        open_ = np.empty(nd)
        open_[0] = close[0] * (1 + gap[0])
        open_[1:] = close[:-1] * (1 + gap[1:])
        # Intraday range tracks current volatility (EWMA of |ret|), so
        # range contraction accompanies vol compression.
        ew_vol = pd.Series(sigma_path).ewm(span=10).mean().to_numpy()
        intraday = ew_vol * srng.uniform(0.6, 1.4, nd) + 0.0015
        high = np.maximum(open_, close) * (1 + intraday)
        low = np.minimum(open_, close) * (1 - intraday)

        # Volume: slow level trend, tied to the vol regime (quiet tape =
        # thin volume), spiky on big moves.
        base_volu = srng.uniform(5e4, 5e6)
        level = np.exp(np.cumsum(srng.normal(0, 0.004, nd)))
        vol_regime = (ew_vol / np.median(ew_vol)) ** 1.2
        volume = (
            base_volu * level * vol_regime
            * (1 + 10 * np.abs(ret))
            * np.exp(srng.normal(0, 0.35, nd))
        ).astype(np.int64)

        frames.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "date": d.date,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "delivery_pct": np.nan,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Main ingest
# ---------------------------------------------------------------------------

def ingest(
    db_path: Path | str = DB_PATH,
    universe_csv: Path | str = UNIVERSE_CSV,
    years: int = 10,
    synthetic: bool = False,
    limit: int | None = None,
) -> dict:
    """Download (or simulate) the universe and load DuckDB. Returns summary.

    Resume capability: symbols already present in `prices` are skipped, so
    an interrupted run can simply be re-run.
    """
    universe = load_universe(universe_csv)
    if limit:
        universe = universe.head(limit)
    con = connect(db_path)
    init_schema(con)

    con.execute("DELETE FROM symbols")
    con.execute("INSERT INTO symbols SELECT * FROM universe")

    delivery_available = False if synthetic else probe_delivery_data()
    con.execute(
        "INSERT OR REPLACE INTO meta VALUES "
        "('data_source', ?), ('delivery_available', ?)",
        ["synthetic" if synthetic else "yfinance", str(delivery_available).lower()],
    )

    done = {
        r[0] for r in con.execute("SELECT DISTINCT symbol FROM prices").fetchall()
    }
    todo = [s for s in universe["symbol"] if s not in done]
    log.info(
        "%d symbols in universe, %d already loaded, %d to fetch%s",
        len(universe), len(done), len(todo),
        "  [SYNTHETIC MODE — SIMULATED PRICES, NOT REAL MARKET DATA]"
        if synthetic else "",
    )

    if synthetic and todo:
        df = generate_synthetic_prices(todo)
        counts = df.groupby("symbol").size()
        keep = counts[counts >= MIN_ROWS].index
        dropped = sorted(set(todo) - set(keep))
        if dropped:
            log.info("dropping %d symbols with < %d years history: %s",
                     len(dropped), MIN_YEARS_HISTORY, dropped[:10])
        df = df[df["symbol"].isin(keep)]
        con.execute("INSERT INTO prices SELECT * FROM df")
    elif todo:
        n_loaded = n_dropped = 0
        for i, sym in enumerate(todo, 1):
            df = download_symbol_yf(sym, years=years)
            if df is None or len(df) < MIN_ROWS:
                n_dropped += 1
                log.info("[%d/%d] %s: %s rows — DROPPED (<%d years)",
                         i, len(todo), sym, 0 if df is None else len(df),
                         MIN_YEARS_HISTORY)
            else:
                con.execute("INSERT OR IGNORE INTO prices SELECT * FROM df")
                n_loaded += 1
                log.info("[%d/%d] %s: %d rows loaded", i, len(todo), sym, len(df))
            time.sleep(0.4)  # polite rate limiting
        log.info("yfinance ingest done: %d loaded, %d dropped", n_loaded, n_dropped)

    summary = con.execute(
        """
        SELECT count(DISTINCT symbol) AS n_symbols,
               min(date) AS first_date, max(date) AS last_date,
               count(*) AS total_rows
        FROM prices
        """
    ).fetchdf().iloc[0]
    con.close()
    return {
        "n_symbols": int(summary["n_symbols"]),
        "first_date": str(summary["first_date"]),
        "last_date": str(summary["last_date"]),
        "total_rows": int(summary["total_rows"]),
        "synthetic": synthetic,
        "delivery_available": delivery_available,
    }
