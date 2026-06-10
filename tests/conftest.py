import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bhav.features import build_fingerprints  # noqa: E402
from bhav.ingest import connect, generate_synthetic_prices, init_schema  # noqa: E402
from bhav.states import build_states  # noqa: E402

SYMBOLS = [f"TEST{i:02d}" for i in range(10)] + ["RELIANCE", "HDFCBANK"]
START, END = "2019-01-01", "2022-12-30"


def make_db(db_path: Path, prices: pd.DataFrame) -> None:
    con = connect(db_path)
    init_schema(con)
    con.register("prices_df", prices)
    con.execute("INSERT INTO prices SELECT * FROM prices_df")
    syms = pd.DataFrame(
        {"symbol": prices["symbol"].unique(), "name": "Test Co", "sector": "TEST"}
    )
    con.register("syms_df", syms)
    con.execute("INSERT INTO symbols SELECT * FROM syms_df")
    con.execute(
        "INSERT OR REPLACE INTO meta VALUES ('data_source','synthetic'), "
        "('delivery_available','false')"
    )
    con.close()


@pytest.fixture(scope="session")
def small_prices() -> pd.DataFrame:
    return generate_synthetic_prices(SYMBOLS, start=START, end=END, seed=123)


@pytest.fixture(scope="session")
def small_db(tmp_path_factory, small_prices) -> Path:
    """A fully built tiny pipeline: prices -> fingerprints -> states."""
    db_path = tmp_path_factory.mktemp("bhav") / "bhav.duckdb"
    make_db(db_path, small_prices)
    build_fingerprints(db_path)
    build_states(db_path)
    return db_path
