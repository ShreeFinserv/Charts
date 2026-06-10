"""Step 3 — behavior state classification.

Deterministic rules over the fingerprint table classify every (symbol, date)
into exactly one state. Rules can overlap, so a fixed precedence order picks
the most specific one:

    PANIC > BREAKDOWN > BREAKOUT > EXHAUSTION > COILING > SLEEPING
          > TRENDING_UP > TRENDING_DOWN > DRIFTING (residual)

Confidence (0-100) reflects how deep inside the rule thresholds the values
sit: the binding (smallest) relative margin across the rule's conditions,
scaled. It is a heuristic ordering aid, not a probability.

Threshold notes: targets are unconditional frequencies on real NSE data
(COILING ~8%, BREAKOUT/BREAKDOWN ~5% each, TRENDING_UP ~15%, PANIC ~3%,
EXHAUSTION ~5%, SLEEPING ~12%). The constants below are the tuning knobs;
re-check frequencies after a real-data ingest with scripts/03_states.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import DB_PATH
from .ingest import connect

log = logging.getLogger("bhav.states")

STATES = [
    "PANIC", "BREAKDOWN", "BREAKOUT", "EXHAUSTION", "COILING",
    "SLEEPING", "TRENDING_UP", "TRENDING_DOWN", "DRIFTING",
]

# --- tuning knobs -----------------------------------------------------------
# Spec defaults appear in trailing comments where the calibrated value
# deviates. Calibrated against the simulated dataset; re-tune after a real
# NSE ingest (synthetic crashes ramp volatility more gradually than real
# ones, so PANIC's vol-ratio gate is looser here).
COIL_VOL_RATIO = 0.8               # spec default 0.7
COIL_RANGE_CONTRACTION = 0.85      # spec default 0.75
COIL_VOLR21 = 0.95                 # spec default 0.9
COIL_ABS_RET21 = 0.05              # spec default 0.04

BREAK_RECENT_SESSIONS = 3          # extreme made within last 3 sessions
BREAK_VOL_PCTILE = 80.0
BREAK_RET5 = 0.03

TREND_SLOPE = 0.15                 # 63-session slope in daily-vol units

PANIC_RET5 = -0.08
PANIC_VOL_RATIO = 1.2              # spec default 1.8
PANIC_UP_VOL_SHARE = 0.50          # spec default 0.45 (down-day dominance)

EXH_NEAR_HIGH = 0.98               # close >= 98% of 63-session high
EXH_VOL_TREND = 0.0
EXH_UVS_DROP = 0.0                 # up-volume share below its value 21 sessions ago

SLEEP_Z_RV21 = -0.84               # ~bottom quintile of own trailing year
SLEEP_VOLR21 = 0.8
# ----------------------------------------------------------------------------


def _margin(series: pd.Series, threshold: float, direction: str) -> pd.Series:
    """Relative depth inside a threshold; <=0 means the condition fails."""
    scale = max(abs(threshold), 0.05)
    if direction == "lt":
        return (threshold - series) / scale
    return (series - threshold) / scale


def classify(fp: pd.DataFrame) -> pd.DataFrame:
    """fp: fingerprints plus helper columns (see build_states). Returns
    symbol, date, state, confidence."""
    n = len(fp)
    state = np.full(n, "", dtype=object)
    conf = np.zeros(n)

    def apply(name: str, margins: list[pd.Series]) -> None:
        m = pd.concat(margins, axis=1)
        hit = (m > 0).all(axis=1) & (state == "")
        depth = m.min(axis=1)
        state[hit.to_numpy()] = name
        conf[hit.to_numpy()] = np.clip(
            depth[hit].to_numpy() * 150, 5, 100
        )

    # PANIC: hard 5-session drop, vol expansion, down-day volume dominance.
    apply("PANIC", [
        _margin(fp["ret_5"], PANIC_RET5, "lt"),
        _margin(fp["vol_ratio_5_63"], PANIC_VOL_RATIO, "gt"),
        _margin(fp["up_vol_share_21"], PANIC_UP_VOL_SHARE, "lt"),
    ])
    # BREAKDOWN: fresh 63-session low on heavy volume with follow-through.
    apply("BREAKDOWN", [
        _margin(fp["sessions_since_low_63"], BREAK_RECENT_SESSIONS, "lt"),
        _margin(fp["vol_pctile_recent3"], BREAK_VOL_PCTILE, "gt"),
        _margin(fp["ret_5"], -BREAK_RET5, "lt"),
    ])
    # BREAKOUT: fresh 63-session high on heavy volume with follow-through.
    apply("BREAKOUT", [
        _margin(fp["sessions_since_high_63"], BREAK_RECENT_SESSIONS, "lt"),
        _margin(fp["vol_pctile_recent3"], BREAK_VOL_PCTILE, "gt"),
        _margin(fp["ret_5"], BREAK_RET5, "gt"),
    ])
    # EXHAUSTION: at the highs but volume and up-volume share fading.
    apply("EXHAUSTION", [
        _margin(fp["close_vs_high63"], EXH_NEAR_HIGH, "gt"),
        _margin(fp["vol_trend_21"], EXH_VOL_TREND, "lt"),
        _margin(fp["uvs_change_21"], EXH_UVS_DROP, "lt"),
    ])
    # COILING: compression in volatility, range, volume; flat price.
    apply("COILING", [
        _margin(fp["vol_ratio_5_63"], COIL_VOL_RATIO, "lt"),
        _margin(fp["range_contraction_10_63"], COIL_RANGE_CONTRACTION, "lt"),
        _margin(fp["volr_21"], COIL_VOLR21, "lt"),
        _margin(fp["ret_21"].abs(), COIL_ABS_RET21, "lt"),
    ])
    # SLEEPING: own-history quiet regime, thin volume.
    apply("SLEEPING", [
        _margin(fp["z_rv_21"], SLEEP_Z_RV21, "lt"),
        _margin(fp["volr_21"], SLEEP_VOLR21, "lt"),
    ])
    # TRENDING UP/DOWN: persistent slope on the right side of the 200SMA.
    apply("TRENDING_UP", [
        _margin(fp["slope_63"], TREND_SLOPE, "gt"),
        _margin(fp["dist_200sma"], 0.0, "gt"),
    ])
    apply("TRENDING_DOWN", [
        _margin(fp["slope_63"], -TREND_SLOPE, "lt"),
        _margin(fp["dist_200sma"], 0.0, "lt"),
    ])

    rest = state == ""
    state[rest] = "DRIFTING"
    conf[rest] = 50.0

    return pd.DataFrame({
        "symbol": fp["symbol"],
        "date": fp["date"],
        "state": state,
        "confidence": np.round(conf).astype(int),
    })


def build_states(db_path: Path | str = DB_PATH) -> dict:
    con = connect(db_path)
    fp = con.execute("SELECT * FROM fingerprints ORDER BY symbol, date").fetchdf()

    # Helper columns (all trailing-window, zero lookahead).
    g = fp.groupby("symbol", sort=False)
    fp["vol_pctile_recent3"] = g["vol_pctile_252"].transform(
        lambda s: s.rolling(3, min_periods=1).max()
    )
    fp["uvs_change_21"] = g["up_vol_share_21"].transform(lambda s: s - s.shift(21))
    # close/63-high from prices (needed for "within 2% of 63-session high").
    px = con.execute(
        "SELECT symbol, date, close FROM prices ORDER BY symbol, date"
    ).fetchdf()
    px["close_vs_high63"] = px.groupby("symbol", sort=False)["close"].transform(
        lambda s: s / s.rolling(63).max()
    )
    fp = fp.merge(px[["symbol", "date", "close_vs_high63"]], on=["symbol", "date"],
                  how="left")
    fp[["uvs_change_21", "close_vs_high63"]] = fp[
        ["uvs_change_21", "close_vs_high63"]
    ].fillna(0.0)

    states = classify(fp)
    con.execute("DROP TABLE IF EXISTS states")
    con.execute("CREATE TABLE states AS SELECT * FROM states")
    freq = (states["state"].value_counts(normalize=True) * 100).round(2)
    con.close()
    return {"n_rows": len(states), "frequencies_pct": freq.to_dict()}
