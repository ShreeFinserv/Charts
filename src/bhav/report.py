"""Step 5 — the Situation Report.

Assembles one JSON per (symbol, date): the contract consumed by the Phase 2
narration layer and the Phase 3 app. Every numeric comes from the engine;
the `plain` strings are template-generated (f-strings), not AI-generated.

All language is descriptive and statistical only — never a recommendation
to act. Keep it that way.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import DB_PATH
from .features import FEATURE_LABELS
from .ingest import connect
from .precedent import precedent_report

log = logging.getLogger("bhav.report")

# Which fingerprint facts lead the report, per state.
STATE_HEADLINE_FACTS: dict[str, list[str]] = {
    "COILING": ["range_contraction_10_63", "vol_ratio_5_63", "volr_21"],
    "BREAKOUT": ["sessions_since_high_63", "vol_pctile_252", "ret_5"],
    "BREAKDOWN": ["sessions_since_low_63", "vol_pctile_252", "ret_5"],
    "TRENDING_UP": ["slope_63", "dist_200sma", "ret_63"],
    "TRENDING_DOWN": ["slope_63", "dist_200sma", "ret_63"],
    "PANIC": ["ret_5", "vol_ratio_5_63", "up_vol_share_21"],
    "EXHAUSTION": ["range_pos_63", "vol_trend_21", "up_vol_share_21"],
    "SLEEPING": ["z_rv_21", "volr_21", "rv_21"],
    "DRIFTING": ["ret_21", "rv_21", "volr_21"],
}

BEARISH_STATES = {"BREAKDOWN", "TRENDING_DOWN", "PANIC"}


def _plain_fact(name: str, value: float) -> str:
    """Template-generated plain-English line for one fingerprint fact."""
    pct = value * 100
    if name == "range_contraction_10_63":
        delta = (1 - value) * 100
        return (f"Daily trading range is {abs(delta):.0f}% "
                f"{'tighter' if delta > 0 else 'wider'} than its 3-month norm")
    if name == "vol_ratio_5_63":
        delta = (1 - value) * 100
        return (f"Short-term volatility is {abs(delta):.0f}% "
                f"{'below' if delta > 0 else 'above'} its 3-month level")
    if name in ("volr_21", "volr_5", "volr_1"):
        delta = (1 - value) * 100
        return (f"Volume running {abs(delta):.0f}% "
                f"{'below' if delta > 0 else 'above'} its 3-month average")
    if name.startswith("ret_"):
        w = name.split("_")[1]
        return f"Price moved {pct:+.1f}% over the last {w} session(s)"
    if name == "dist_200sma":
        return (f"Price is {abs(pct):.1f}% "
                f"{'above' if value >= 0 else 'below'} its 200-session average")
    if name in ("sessions_since_high_63", "sessions_since_low_63"):
        kind = "high" if "high" in name else "low"
        return f"Set its 3-month {kind} {value:.0f} session(s) ago"
    if name == "vol_pctile_252":
        return f"Today's volume sits at the {value:.0f}th percentile of the past year"
    if name == "up_vol_share_21":
        return f"{pct:.0f}% of the past month's volume traded on up days"
    if name == "vol_trend_21":
        return (f"Volume has been {'fading' if value < 0 else 'building'} "
                f"over the past month")
    if name == "slope_63":
        return (f"3-month trend slope is {value:.2f} daily-volatility units "
                f"per session ({'persistent' if abs(value) > 0.5 else 'mild'})")
    if name == "range_pos_63":
        return f"Close sits at {pct:.0f}% of its 3-month high-low range"
    if name == "z_rv_21":
        return (f"Volatility is {abs(value):.1f} standard deviations "
                f"{'below' if value < 0 else 'above'} its own 1-year norm")
    if name == "rv_21":
        return f"1-month realized volatility is {pct:.0f}% annualized"
    return f"{FEATURE_LABELS[name]}: {value:.3f}"


def build_report(symbol: str, date: str | None = None, k: int = 500,
                 db_path: str = str(DB_PATH)) -> dict:
    con = connect(db_path)
    try:
        if date is None:
            row = con.execute(
                "SELECT max(date) FROM fingerprints WHERE symbol=?", [symbol]
            ).fetchone()
            if row is None or row[0] is None:
                raise KeyError(f"no fingerprints for symbol {symbol!r}")
            date = str(row[0])[:10]  # ISO date, no time component

        fp = con.execute(
            "SELECT * FROM fingerprints WHERE symbol=? AND date=?",
            [symbol, date],
        ).fetchdf()
        if fp.empty:
            raise KeyError(f"no fingerprint for {symbol} on {date}")
        fp = fp.iloc[0]

        st = con.execute(
            "SELECT state, confidence FROM states WHERE symbol=? AND date=?",
            [symbol, date],
        ).fetchone()
        state, confidence = (st if st else ("DRIFTING", 50))

        deliv_avail = (
            con.execute(
                "SELECT value FROM meta WHERE key='delivery_available'"
            ).fetchone() or ("false",)
        )[0] == "true"

        # Invalidation level: the 21-session closing extreme on the other
        # side of the current read (a fact about recent structure, not advice).
        lvl = con.execute(
            """
            SELECT min(close), max(close) FROM (
                SELECT close FROM prices WHERE symbol=? AND date<=?
                ORDER BY date DESC LIMIT 21
            )
            """,
            [symbol, date],
        ).fetchone()
        low21, high21 = float(lvl[0]), float(lvl[1])
    finally:
        con.close()

    if state in BEARISH_STATES:
        invalidation = {
            "plain": (f"This read weakens if price closes above "
                      f"{high21:,.0f} (the 21-session high)"),
            "level": round(high21, 2),
        }
    else:
        invalidation = {
            "plain": (f"This read weakens if price closes below "
                      f"{low21:,.0f} (the 21-session low)"),
            "level": round(low21, 2),
        }

    facts = [
        {
            "fact": f,
            "value": round(float(fp[f]), 4),
            "plain": _plain_fact(f, float(fp[f])),
        }
        for f in STATE_HEADLINE_FACTS[state]
    ]

    sigma_daily = float(fp["rv_63"]) / np.sqrt(252.0)
    move_sigmas = abs(float(fp["ret_1"])) / sigma_daily if sigma_daily > 0 else 0.0

    prec = precedent_report(symbol, date, k=k, db_path=db_path)
    outc = {h: dict(prec["outcomes"][h]) for h in ("h5", "h10", "h21")}
    outc["h21"]["worst_decile_dd"] = prec["outcomes"]["worst_decile_dd"]
    base = {h: dict(prec["baseline"][h]) for h in ("h5", "h10", "h21")}
    base["h21"]["worst_decile_dd"] = prec["baseline"]["worst_decile_dd"]

    return {
        "symbol": symbol,
        "date": str(date),
        "state": {"name": state, "confidence": int(confidence)},
        "headline_facts": facts,
        "who": {
            "up_volume_share": round(float(fp["up_vol_share_21"]), 4),
            "delivery_z": round(float(fp["deliv_z_252"]), 4),
            "delivery_available": deliv_avail,
        },
        "unusualness": {
            "volume_percentile_252": round(float(fp["vol_pctile_252"]), 1),
            "move_size_in_sigmas": round(move_sigmas, 2),
        },
        "precedents": {
            "n": prec["n"],
            "top_similarity": prec["top_similarity"],
            "outcomes": outc,
            "baseline": base,
        },
        "invalidation": invalidation,
    }
