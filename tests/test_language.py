"""Acceptance criterion 6: no buy/sell/target-price recommendation language
anywhere in code or output."""

import json
import re
from pathlib import Path

from bhav.report import build_report

ROOT = Path(__file__).resolve().parents[1]

BANNED = re.compile(
    r"\b(buy|sell|buying opportunity|selling opportunity|target price|"
    r"price target|stop[- ]loss|book profits?|(?<!\.)accumulate|go long|go short|"
    r"should (?:buy|sell|enter|exit))\b",
    re.IGNORECASE,
)


def test_source_code_clean():
    for path in list(ROOT.glob("src/**/*.py")) + list(ROOT.glob("scripts/*.py")):
        text = path.read_text()
        hits = BANNED.findall(text)
        assert not hits, f"{path}: {hits}"


def test_generated_report_clean(small_db):
    import duckdb

    con = duckdb.connect(str(small_db), read_only=True)
    sym, date = con.execute(
        "SELECT symbol, date FROM fingerprints ORDER BY date LIMIT 1 OFFSET 300"
    ).fetchone()
    con.close()
    rep = build_report(sym, str(date), k=50, db_path=str(small_db))
    text = json.dumps(rep)
    hits = BANNED.findall(text)
    assert not hits, hits
