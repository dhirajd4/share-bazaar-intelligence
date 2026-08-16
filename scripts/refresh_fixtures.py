"""Regenerate committed market fixtures from live yfinance data.

Run this to add a regime or refresh a cache; the output is committed so that
tests and offline runs use real numbers without touching the network.

    .venv/bin/python scripts/refresh_fixtures.py

Note that Yahoo occasionally revises historical bars. Refreshing a fixture can
therefore change eval baselines — review the diff rather than committing blind.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yfinance as yf

FIXTURES = Path(__file__).resolve().parents[1] / "src" / "contagion" / "data" / "fixtures"

# One entry per replayed regime. `start` is padded before the event so agents
# have real lookback history rather than starting cold on the crash itself.
REGIMES = {
    "spy_2010_flash_crash": {
        "description": "SPY around the May 6, 2010 Flash Crash.",
        "tickers": ["SPY"],
        "start": "2010-04-01",
        "end": "2010-05-29",
    },
}


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, spec in REGIMES.items():
        bars: dict[str, list[dict]] = {}
        for ticker in spec["tickers"]:
            frame = yf.Ticker(ticker).history(
                start=spec["start"], end=spec["end"], auto_adjust=False
            )
            if frame.empty:
                print(f"  !! no data returned for {ticker}", file=sys.stderr)
                return 1
            bars[ticker] = [
                {
                    "date": index.date().isoformat(),
                    "open": round(float(row["Open"]), 4),
                    "high": round(float(row["High"]), 4),
                    "low": round(float(row["Low"]), 4),
                    "close": round(float(row["Close"]), 4),
                    "volume": int(row["Volume"]),
                }
                for index, row in frame.iterrows()
            ]
            print(f"  {ticker}: {len(bars[ticker])} bars")

        payload = {
            "name": name,
            "description": spec["description"],
            "source": "yfinance (Yahoo Finance), auto_adjust=False",
            "bars": bars,
        }
        out = FIXTURES / f"{name}.json"
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
