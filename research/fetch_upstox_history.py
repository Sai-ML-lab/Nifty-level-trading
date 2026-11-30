"""Download NIFTY 50 5-minute and daily candles from the Upstox v3 historical API.

    python research/fetch_upstox_history.py --start 2023-01-01 --end 2025-12-31 --out data/history

Minute candles are requested one calendar month at a time (the API's range limit for
1-15 minute intervals). A token in UPSTOX_ANALYTICS_TOKEN / UPSTOX_ACCESS_TOKEN is sent
if present.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nifty_trader.upstox import normalize_candles  # noqa: E402

BASE = "https://api.upstox.com/v3/historical-candle"
KEY = quote("NSE_INDEX|Nifty 50", safe="")


def _get(url: str) -> list:
    token = os.getenv("UPSTOX_ANALYTICS_TOKEN") or os.getenv("UPSTOX_ACCESS_TOKEN")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(4):
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json().get("data", {}).get("candles") or []
    raise RuntimeError(f"rate limited: {url}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/history"))
    ap.add_argument("--instrument", default="NSE_INDEX|Nifty 50",
                    help='e.g. "NSE_INDEX|Nifty Bank" or "NSE_INDEX|Nifty Fin Service"')
    ap.add_argument("--vix-only", action="store_true",
                    help="only download India VIX daily candles to <out>/vix_daily.csv")
    a = ap.parse_args()
    if a.vix_only:
        a.out.mkdir(parents=True, exist_ok=True)
        vkey = quote("NSE_INDEX|India VIX", safe="")
        start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
        vix = normalize_candles(_get(f"{BASE}/{vkey}/days/1/{end:%Y-%m-%d}/{(start - pd.Timedelta(days=10)):%Y-%m-%d}"))
        vix.to_csv(a.out / "vix_daily.csv", index=False)
        print(f"saved {len(vix)} VIX daily candles to {a.out}")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    key = quote(a.instrument, safe="")
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    rows = []
    month = start.replace(day=1)
    while month <= end:
        frm = max(month, start)
        to = min(month + pd.offsets.MonthEnd(0), end)
        rows += _get(f"{BASE}/{key}/minutes/5/{to:%Y-%m-%d}/{frm:%Y-%m-%d}")
        print(f"{frm:%Y-%m}: {len(rows)} candles so far", flush=True)
        month += pd.offsets.MonthBegin(1)
        time.sleep(0.3)
    candles = normalize_candles(rows)
    daily = normalize_candles(_get(f"{BASE}/{key}/days/1/{end:%Y-%m-%d}/{(start - pd.Timedelta(days=10)):%Y-%m-%d}"))
    candles.to_csv(a.out / "nifty_5m.csv", index=False)
    daily.to_csv(a.out / "nifty_daily.csv", index=False)
    print(f"saved {len(candles)} 5m candles and {len(daily)} daily candles to {a.out}")


if __name__ == "__main__":
    main()
