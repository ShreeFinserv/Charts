"""Step 6 — minimal API. Exactly three endpoints, nothing else."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .report import build_report

app = FastAPI(title="BHAV Precedent Engine", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/report/{symbol}")
def report_latest(symbol: str) -> dict:
    try:
        return build_report(symbol.upper())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/report/{symbol}/{date}")
def report_for_date(symbol: str, date: str) -> dict:
    try:
        return build_report(symbol.upper(), date)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
