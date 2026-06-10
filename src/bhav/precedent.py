"""Step 4 — precedent search + outcome statistics.

Brute-force cosine similarity over the normalized fingerprint matrix
(~1.2M x 48 float32 — a single matrix-vector product, well under 2s).

Exclusion rules for honest matching:
  * any fingerprint dated within 21 sessions of the query date (no peeking
    at adjacent days of the same market situation),
  * any fingerprint less than 21 sessions before the end of available data
    (its outcome window must be fully observable),
  * the query symbol's own fingerprints within +/-63 sessions of the query.

Statistical honesty (non-negotiable): every outcomes table is computed
alongside the same statistics for k random (symbol, date) pairs from the
same period, so precedent stats are always read against market drift.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import DB_PATH
from .ingest import connect

log = logging.getLogger("bhav.precedent")

HORIZONS = (5, 10, 21)
OUTCOME_WINDOW = 21          # sessions; must be fully observable
ADJACENT_EXCLUDE = 21        # sessions around query date (all symbols)
SELF_EXCLUDE = 63            # sessions around query date (query symbol)


@functools.lru_cache(maxsize=2)
def _load_search_space(db_path: str = str(DB_PATH)):
    data_dir = Path(db_path).parent
    matrix = np.load(data_dir / "search_matrix.npy")
    index = pd.read_parquet(data_dir / "search_index.parquet")
    index["date"] = pd.to_datetime(index["date"]).dt.date
    norms = np.linalg.norm(matrix, axis=1)
    norms[norms == 0] = 1.0

    con = connect(db_path)
    px = con.execute(
        "SELECT symbol, date, close FROM prices ORDER BY symbol, date"
    ).fetchdf()
    con.close()
    px["date"] = pd.to_datetime(px["date"]).dt.date
    closes = {
        sym: (g["date"].to_numpy(), g["close"].to_numpy(float))
        for sym, g in px.groupby("symbol", sort=False)
    }
    # Trading-session ordinals from the union of all dates.
    all_dates = np.array(sorted(px["date"].unique()))
    date_ord = {d: i for i, d in enumerate(all_dates)}
    index_ord = index["date"].map(date_ord).to_numpy()
    return matrix, index, norms, closes, date_ord, index_ord, all_dates


def find_precedents(
    symbol: str, date: str, k: int = 500, db_path: str = str(DB_PATH)
) -> pd.DataFrame:
    """Top-k most similar historical (symbol, date) moments."""
    matrix, index, norms, _, date_ord, index_ord, all_dates = _load_search_space(
        db_path
    )
    qdate = pd.Timestamp(date).date()
    qpos = index.index[(index["symbol"] == symbol) & (index["date"] == qdate)]
    if len(qpos) == 0:
        raise KeyError(f"no fingerprint for {symbol} on {date}")
    qi = int(qpos[0])
    q = matrix[qi]
    qn = norms[qi]

    sims = (matrix @ q) / (norms * qn)

    qord = date_ord[qdate]
    end_ord = len(all_dates) - 1
    valid = np.abs(index_ord - qord) >= ADJACENT_EXCLUDE
    valid &= (end_ord - index_ord) >= OUTCOME_WINDOW
    own = (index["symbol"] == symbol).to_numpy()
    valid &= ~(own & (np.abs(index_ord - qord) < SELF_EXCLUDE))
    sims = np.where(valid, sims, -np.inf)

    k = min(k, int(valid.sum()))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return pd.DataFrame({
        "symbol": index["symbol"].iloc[top].to_numpy(),
        "date": index["date"].iloc[top].to_numpy(),
        "similarity": sims[top],
    })


def _forward_stats(symbol: str, date, closes: dict) -> dict | None:
    """Forward returns at +5/+10/+21 and max drawdown within +21 sessions."""
    dates, cl = closes[symbol]
    i = np.searchsorted(dates, date)
    if i >= len(dates) or dates[i] != date or i + OUTCOME_WINDOW >= len(cl):
        return None
    entry = cl[i]
    out = {f"h{h}": cl[i + h] / entry - 1 for h in HORIZONS}
    window = cl[i: i + OUTCOME_WINDOW + 1]
    running_peak = np.maximum.accumulate(window)
    out["max_dd_21"] = float((window / running_peak - 1).min())
    return out


def outcomes(matches: pd.DataFrame, db_path: str = str(DB_PATH)) -> dict:
    """Aggregate outcome distribution for a set of (symbol, date) matches."""
    _, _, _, closes, _, _, _ = _load_search_space(db_path)
    rows = [
        s for s in (
            _forward_stats(m.symbol, m.date, closes)
            for m in matches.itertuples()
        ) if s is not None
    ]
    df = pd.DataFrame(rows)
    agg: dict = {"n": len(df)}
    for h in HORIZONS:
        col = df[f"h{h}"]
        agg[f"h{h}"] = {
            "median": round(float(col.median()), 4),
            "q1": round(float(col.quantile(0.25)), 4),
            "q3": round(float(col.quantile(0.75)), 4),
            "pct_positive": round(float((col > 0).mean()), 4),
        }
    agg["worst_decile_dd"] = round(float(df["max_dd_21"].quantile(0.10)), 4)
    return agg


def random_baseline(
    k: int = 500, seed: int = 7, db_path: str = str(DB_PATH)
) -> pd.DataFrame:
    """k random (symbol, date) fingerprints whose outcome window is observable."""
    _, index, _, _, _, index_ord, all_dates = _load_search_space(db_path)
    end_ord = len(all_dates) - 1
    eligible = np.flatnonzero((end_ord - index_ord) >= OUTCOME_WINDOW)
    rng = np.random.default_rng(seed)
    pick = rng.choice(eligible, size=min(k, len(eligible)), replace=False)
    return index.iloc[pick][["symbol", "date"]].reset_index(drop=True)


def precedent_report(
    symbol: str, date: str, k: int = 500, db_path: str = str(DB_PATH)
) -> dict:
    """Precedents + outcomes + mandatory random baseline, one call."""
    matches = find_precedents(symbol, date, k=k, db_path=db_path)
    return {
        "n": len(matches),
        "top_similarity": round(float(matches["similarity"].max()), 4),
        "matches": matches,
        "outcomes": outcomes(matches, db_path=db_path),
        "baseline": outcomes(random_baseline(k=k, db_path=db_path),
                             db_path=db_path),
    }
