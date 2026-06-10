#!/usr/bin/env python3
"""Step 6 — serve the Situation Report API.

Usage: python scripts/05_serve.py [--port 8000]
Then open http://localhost:8000/report/RELIANCE
"""

import argparse

import _path  # noqa: F401
import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run("bhav.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
