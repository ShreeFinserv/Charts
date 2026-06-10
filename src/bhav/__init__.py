"""BHAV Phase 1 — The Precedent Engine."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "bhav.duckdb"
UNIVERSE_CSV = DATA_DIR / "universe_nifty500.csv"
SEARCH_MATRIX_PATH = DATA_DIR / "search_matrix.npy"
SEARCH_INDEX_PATH = DATA_DIR / "search_index.parquet"

# Minimum prior trading sessions before a fingerprint exists for a date.
WARMUP_SESSIONS = 252
