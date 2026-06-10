"""Step 2 — the 48-dimension fingerprint.

For every (symbol, date) with at least 252 prior trading sessions, compute a
fingerprint describing recent behavior. HARD RULE: every feature for date D
uses only data on or before D (rolling windows end at D; nothing is centered
or shifted backward). tests/test_lookahead.py enforces this.

Feature groups (48 dims total):
  A. Trend shape (12)      B. Volatility regime (8)   C. Volume character (10)
  D. Behavior events (10)  E. Relative context (8)

"High"/"low" levels use closing prices throughout (robust to wick noise);
intraday high/low feed only range/ATR/CLV features.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import DB_PATH, WARMUP_SESSIONS
from .ingest import connect

log = logging.getLogger("bhav.features")

ANN = np.sqrt(252.0)

# Canonical fingerprint dimension order. Search vectors use exactly this.
FEATURES: list[str] = [
    # A — trend shape (12)
    "ret_1", "ret_5", "ret_10", "ret_21", "ret_63", "ret_126",
    "slope_21", "slope_63",
    "range_pos_21", "range_pos_63", "range_pos_126", "range_pos_252",
    # B — volatility regime (8)
    "rv_5", "rv_21", "rv_63",
    "vol_ratio_5_63", "atr14_pct", "range_contraction_10_63",
    "max_move_10_sigma", "shock_count_21",
    # C — volume character (10)
    "volr_1", "volr_5", "volr_21", "vol_trend_21", "up_vol_share_21",
    "vol_pctile_252", "pv_corr_21",
    "deliv_avg_21", "deliv_z_252", "deliv_trend_21",
    # D — behavior events (10)
    "sessions_since_high_63", "sessions_since_low_63",
    "new_high_252_5d", "new_low_252_5d",
    "gap_avg_10", "gap_count_21", "streak", "failed_move",
    "clv_10", "dist_200sma",
    # E — relative context (8)
    "xs_pct_ret_21", "xs_pct_rv_21", "xs_pct_volr_21", "xs_pct_dist200",
    "z_ret_21", "z_rv_21", "z_volr_21", "z_dist200",
]
assert len(FEATURES) == 48

# Plain-English label per feature, used by reports and the checkpoint script.
FEATURE_LABELS: dict[str, str] = {
    "ret_1": "Return over the last 1 session",
    "ret_5": "Return over the last 5 sessions",
    "ret_10": "Return over the last 10 sessions",
    "ret_21": "Return over the last 21 sessions (~1 month)",
    "ret_63": "Return over the last 63 sessions (~3 months)",
    "ret_126": "Return over the last 126 sessions (~6 months)",
    "slope_21": "21-session log-price trend slope, in units of daily volatility",
    "slope_63": "63-session log-price trend slope, in units of daily volatility",
    "range_pos_21": "Where the close sits in its 21-session high-low range (0=low, 1=high)",
    "range_pos_63": "Where the close sits in its 63-session high-low range (0=low, 1=high)",
    "range_pos_126": "Where the close sits in its 126-session high-low range (0=low, 1=high)",
    "range_pos_252": "Where the close sits in its 252-session high-low range (0=low, 1=high)",
    "rv_5": "Realized volatility over 5 sessions, annualized",
    "rv_21": "Realized volatility over 21 sessions, annualized",
    "rv_63": "Realized volatility over 63 sessions, annualized",
    "vol_ratio_5_63": "5-session vol divided by 63-session vol (under 1 = compression)",
    "atr14_pct": "14-session average true range as a fraction of price",
    "range_contraction_10_63": "10-session avg daily range divided by 63-session avg daily range",
    "max_move_10_sigma": "Largest single-day move in the last 10 sessions, in 63-session daily-vol units",
    "shock_count_21": "Sessions in the last 21 with a move bigger than 2x normal daily vol",
    "volr_1": "Today's volume divided by 63-session average volume",
    "volr_5": "5-session average volume divided by 63-session average volume",
    "volr_21": "21-session average volume divided by 63-session average volume",
    "vol_trend_21": "21-session volume trend slope, relative to average volume",
    "up_vol_share_21": "Fraction of the last 21 sessions' volume that traded on up days",
    "vol_pctile_252": "Today's volume percentile vs the trailing 252 sessions (0-100)",
    "pv_corr_21": "Correlation between daily returns and volume over 21 sessions",
    "deliv_avg_21": "21-session average delivery percentage",
    "deliv_z_252": "Today's delivery % vs its own 252-session distribution (z-score)",
    "deliv_trend_21": "21-session delivery percentage trend slope",
    "sessions_since_high_63": "Sessions since the 63-session closing high",
    "sessions_since_low_63": "Sessions since the 63-session closing low",
    "new_high_252_5d": "Made a new 252-session closing high within the last 5 sessions (0/1)",
    "new_low_252_5d": "Made a new 252-session closing low within the last 5 sessions (0/1)",
    "gap_avg_10": "Average opening gap over the last 10 sessions",
    "gap_count_21": "Opening gaps larger than 1% in the last 21 sessions",
    "streak": "Current consecutive up/down day streak (signed)",
    "failed_move": "Made a 63-session high in the last 10 sessions but fell back below the prior range top (0/1)",
    "clv_10": "Average close location within the day's range over 10 sessions (0=low, 1=high)",
    "dist_200sma": "Distance of close from its 200-session moving average (fraction)",
    "xs_pct_ret_21": "21-session return: percentile rank vs the whole universe today (0-1)",
    "xs_pct_rv_21": "21-session volatility: percentile rank vs the whole universe today (0-1)",
    "xs_pct_volr_21": "21-session volume ratio: percentile rank vs the whole universe today (0-1)",
    "xs_pct_dist200": "Distance from 200SMA: percentile rank vs the whole universe today (0-1)",
    "z_ret_21": "21-session return vs the stock's own trailing year (z-score)",
    "z_rv_21": "21-session volatility vs the stock's own trailing year (z-score)",
    "z_volr_21": "21-session volume ratio vs the stock's own trailing year (z-score)",
    "z_dist200": "Distance from 200SMA vs the stock's own trailing year (z-score)",
}
assert set(FEATURE_LABELS) == set(FEATURES)

DELIVERY_FEATURES = ("deliv_avg_21", "deliv_z_252", "deliv_trend_21")


def _roll_slope(y: np.ndarray, w: int) -> np.ndarray:
    """Trailing OLS slope of y on 0..w-1, per session. NaN until w-1."""
    t = np.arange(w, dtype=float)
    t_c = t - t.mean()
    denom = (t_c**2).sum()
    out = np.full(len(y), np.nan)
    if len(y) >= w:
        wins = np.lib.stride_tricks.sliding_window_view(y, w)
        out[w - 1:] = wins @ t_c / denom
    return out


def _roll_argmax_age(x: np.ndarray, w: int) -> np.ndarray:
    """Sessions since the max of the trailing w-window (0 = today is the max)."""
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        wins = np.lib.stride_tricks.sliding_window_view(x, w)
        # Scan reversed windows: rightmost (most recent) max => smallest age.
        out[w - 1:] = np.argmax(wins[:, ::-1], axis=1)
    return out


def _roll_pctile_of_last(x: np.ndarray, w: int) -> np.ndarray:
    """Percentile (0-100) of today's value within the trailing w-window."""
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        wins = np.lib.stride_tricks.sliding_window_view(x, w)
        out[w - 1:] = (wins <= wins[:, -1:]).mean(axis=1) * 100.0
    return out


def _streak(ret: np.ndarray) -> np.ndarray:
    """Signed consecutive up/down-day streak."""
    sign = np.sign(ret)
    out = np.zeros(len(ret))
    run = 0.0
    for i in range(len(ret)):  # simple scan; ~2500 iters per symbol
        s = sign[i]
        if s == 0 or np.isnan(s):
            run = 0.0
        elif run * s > 0:
            run += s
        else:
            run = s
        out[i] = run
    return out


def compute_symbol_features(g: pd.DataFrame, delivery_available: bool) -> pd.DataFrame:
    """All per-symbol features for one symbol's price history (date-sorted)."""
    g = g.sort_values("date").reset_index(drop=True)
    c = g["close"].to_numpy(float)
    h = g["high"].to_numpy(float)
    lo = g["low"].to_numpy(float)
    o = g["open"].to_numpy(float)
    v = g["volume"].to_numpy(float)
    logc = np.log(c)
    cs = pd.Series(c)
    r = pd.Series(np.diff(logc, prepend=np.nan))  # daily log return

    out = pd.DataFrame({"symbol": g["symbol"], "date": g["date"]})

    # --- A: trend shape ---
    for w in (1, 5, 10, 21, 63, 126):
        out[f"ret_{w}"] = cs / cs.shift(w) - 1
    sd63 = r.rolling(63).std()
    out["slope_21"] = _roll_slope(logc, 21) / sd63.to_numpy()
    out["slope_63"] = _roll_slope(logc, 63) / sd63.to_numpy()
    for w in (21, 63, 126, 252):
        hi_w = pd.Series(h).rolling(w).max()
        lo_w = pd.Series(lo).rolling(w).min()
        rng = (hi_w - lo_w).replace(0, np.nan)
        out[f"range_pos_{w}"] = ((cs - lo_w) / rng).clip(0, 1).fillna(0.5)

    # --- B: volatility regime ---
    for w in (5, 21, 63):
        out[f"rv_{w}"] = r.rolling(w).std() * ANN
    out["vol_ratio_5_63"] = out["rv_5"] / out["rv_63"].replace(0, np.nan)
    pc = cs.shift(1)
    tr = pd.concat(
        [pd.Series(h) - pd.Series(lo), (pd.Series(h) - pc).abs(),
         (pd.Series(lo) - pc).abs()], axis=1
    ).max(axis=1)
    out["atr14_pct"] = tr.rolling(14).mean() / cs
    day_rng = pd.Series((h - lo) / c)
    out["range_contraction_10_63"] = (
        day_rng.rolling(10).mean() / day_rng.rolling(63).mean().replace(0, np.nan)
    )
    out["max_move_10_sigma"] = (
        r.abs().rolling(10).max() / sd63.replace(0, np.nan)
    )
    shock = (r.abs() > 2 * sd63.shift(1)).astype(float)
    out["shock_count_21"] = shock.rolling(21).sum()

    # --- C: volume character ---
    vs = pd.Series(v)
    v63 = vs.rolling(63).mean().replace(0, np.nan)
    out["volr_1"] = vs / v63
    out["volr_5"] = vs.rolling(5).mean() / v63
    out["volr_21"] = vs.rolling(21).mean() / v63
    out["vol_trend_21"] = _roll_slope(v, 21) / vs.rolling(21).mean().replace(
        0, np.nan
    ).to_numpy()
    up_vol = vs.where(r > 0, 0.0)
    out["up_vol_share_21"] = up_vol.rolling(21).sum() / vs.rolling(21).sum().replace(
        0, np.nan
    )
    out["vol_pctile_252"] = _roll_pctile_of_last(v, 252)
    out["pv_corr_21"] = r.rolling(21).corr(vs)

    if delivery_available and g["delivery_pct"].notna().any():
        d = g["delivery_pct"].astype(float)
        out["deliv_avg_21"] = d.rolling(21).mean()
        mu, sd = d.rolling(252).mean(), d.rolling(252).std().replace(0, np.nan)
        out["deliv_z_252"] = (d - mu) / sd
        out["deliv_trend_21"] = _roll_slope(d.to_numpy(), 21) / d.rolling(
            21
        ).mean().replace(0, np.nan).to_numpy()
    else:
        for col in DELIVERY_FEATURES:
            out[col] = 0.0

    # --- D: behavior events ---
    out["sessions_since_high_63"] = _roll_argmax_age(c, 63)
    out["sessions_since_low_63"] = _roll_argmax_age(-c, 63)
    max252 = cs.rolling(252).max()
    min252 = cs.rolling(252).min()
    new_hi = (cs >= max252).astype(float)
    new_lo = (cs <= min252).astype(float)
    out["new_high_252_5d"] = (new_hi.rolling(5).max()).fillna(0)
    out["new_low_252_5d"] = (new_lo.rolling(5).max()).fillna(0)
    gap = pd.Series(o) / pc - 1
    out["gap_avg_10"] = gap.rolling(10).mean()
    out["gap_count_21"] = (gap.abs() > 0.01).astype(float).rolling(21).sum()
    out["streak"] = _streak(r.to_numpy())
    max63 = cs.rolling(63).max()
    made_high_10 = (cs >= max63).astype(float).rolling(10).max()
    prior_top = max63.shift(11)
    out["failed_move"] = ((made_high_10 > 0) & (cs < prior_top)).astype(float)
    hl = pd.Series(h - lo).replace(0, np.nan)
    clv = ((cs - lo) / hl).clip(0, 1).fillna(0.5)
    out["clv_10"] = clv.rolling(10).mean()
    out["dist_200sma"] = cs / cs.rolling(200).mean() - 1

    # --- E own-history z-scores (cross-sectional part happens later) ---
    # min_periods=52: base features themselves need up to 200 warm-up
    # sessions, so a strict 252-obs z-window would stay NaN past the global
    # 252-session warm-up. A partial (>=52 obs) trailing window keeps the
    # z-scores defined with zero lookahead.
    for src, name in (
        ("ret_21", "z_ret_21"), ("rv_21", "z_rv_21"),
        ("volr_21", "z_volr_21"), ("dist_200sma", "z_dist200"),
    ):
        x = out[src]
        mu = x.rolling(252, min_periods=52).mean()
        sd = x.rolling(252, min_periods=52).std().replace(0, np.nan)
        out[name] = (x - mu) / sd

    # Fingerprints exist only after the warm-up period.
    out = out.iloc[WARMUP_SESSIONS:].reset_index(drop=True)
    return out


def build_fingerprints(db_path: Path | str = DB_PATH) -> dict:
    """Compute all fingerprints, store raw table + normalized search matrix."""
    con = connect(db_path)
    delivery_available = (
        con.execute(
            "SELECT value FROM meta WHERE key='delivery_available'"
        ).fetchone()
        or ("false",)
    )[0] == "true"

    prices = con.execute(
        "SELECT symbol, date, open, high, low, close, volume, delivery_pct "
        "FROM prices ORDER BY symbol, date"
    ).fetchdf()
    log.info("computing fingerprints for %d rows, %d symbols (delivery=%s)",
             len(prices), prices["symbol"].nunique(), delivery_available)

    parts = [
        compute_symbol_features(g, delivery_available)
        for _, g in prices.groupby("symbol", sort=False)
    ]
    fp = pd.concat(parts, ignore_index=True)

    # --- E cross-sectional percentile ranks (same-date, across universe) ---
    for src, name in (
        ("ret_21", "xs_pct_ret_21"), ("rv_21", "xs_pct_rv_21"),
        ("volr_21", "xs_pct_volr_21"), ("dist_200sma", "xs_pct_dist200"),
    ):
        fp[name] = fp.groupby("date")[src].rank(pct=True)

    nan_audit = fp[FEATURES].isna().sum()
    fp[FEATURES] = fp[FEATURES].fillna(0.0)

    fp = fp[["symbol", "date"] + FEATURES]
    con.execute("DROP TABLE IF EXISTS fingerprints")
    con.execute("CREATE TABLE fingerprints AS SELECT * FROM fp")

    # --- normalized search matrix: z-score per dim over full history, clip ±5
    mat = fp[FEATURES].to_numpy(np.float64)
    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    std_safe = np.where(std < 1e-12, 1.0, std)
    norm = np.clip((mat - mean) / std_safe, -5, 5).astype(np.float32)

    scaler = pd.DataFrame({"feature": FEATURES, "mean": mean, "std": std_safe})
    con.execute("DROP TABLE IF EXISTS scaler")
    con.execute("CREATE TABLE scaler AS SELECT * FROM scaler")

    # Search matrix lives next to the duckdb file.
    data_dir = Path(db_path).parent
    np.save(data_dir / "search_matrix.npy", norm)
    fp[["symbol", "date"]].to_parquet(data_dir / "search_index.parquet",
                                      index=False)
    con.close()

    return {
        "n_fingerprints": len(fp),
        "n_symbols": fp["symbol"].nunique(),
        "nan_audit": nan_audit.to_dict(),
        "delivery_available": delivery_available,
    }


def get_fingerprint(
    con: duckdb.DuckDBPyConnection, symbol: str, date: str
) -> pd.Series | None:
    row = con.execute(
        "SELECT * FROM fingerprints WHERE symbol=? AND date=?", [symbol, date]
    ).fetchdf()
    return None if row.empty else row.iloc[0]
