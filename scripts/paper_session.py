#!/usr/bin/env python3
"""Run one bounded paper-trading session, then tidy the database and export a ledger.

Built for the free GitHub Actions schedule in .github/workflows/paper-trade.yml, but it
runs anywhere:

    python scripts/paper_session.py                 # stop at 12:00 or 15:32 IST (auto)
    python scripts/paper_session.py --stop-at 15:32
    python scripts/paper_session.py --export-only --ledger-dir ledger

Paper only: it refuses to start if live trading is armed.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_trader.config import settings  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
OPEN = dtime(9, 15)
CLOSE_POLLING = dtime(15, 32)  # after the 15:20 time exit has run


def auto_stop(now: datetime) -> dtime:
    """A morning run hands over at 12:00 (GitHub jobs are capped at 6 hours)."""
    return dtime(12, 0) if now.time() < dtime(11, 30) else CLOSE_POLLING


def run(stop_at: dtime, poll_seconds: int) -> dict:
    from nifty_trader.engine import TradingEngine
    from nifty_trader.risk import market_is_open

    engine = TradingEngine(settings)
    ok = fails = 0
    today = datetime.now(IST).date()
    print(f"PAPER_SESSION_START stop_at={stop_at:%H:%M} fb_enabled={settings.fb_enabled}", flush=True)
    while True:
        now = datetime.now(IST)
        if now.date() != today or now.time() >= stop_at:
            break
        if now.weekday() >= 5:
            print("Weekend: nothing to do", flush=True)
            break
        if now.time() < OPEN:
            time.sleep(min(60, max(1, (datetime.combine(today, OPEN, IST) - now).total_seconds())))
            continue
        if market_is_open(now):
            try:
                result = engine.run_once(now=now, execute_paper=True)
                ok += 1
                fb = result["indicator_context"].get("failed_breakout", {})
                print(f"{result['timestamp']} spot={result['spot']:.2f} fb={fb.get('status', '-')} "
                      f"events={len(result['events'])}", flush=True)
                for event in result["events"]:
                    print(event, flush=True)
            except Exception as exc:  # keep polling; every error is in the audit table
                fails += 1
                engine.store.save_event({"type": "ENGINE_ERROR", "error": f"{type(exc).__name__}: {exc}"},
                                        event_timestamp=now.isoformat())
                print(f"{now.isoformat()} ENGINE_ERROR {type(exc).__name__}: {exc}", flush=True)
                last = engine.store.get_state("last_refresh", "")
                if ok == 0 and fails >= 20 and not last.startswith(today.isoformat()):
                    print("No market data after 20 tries today: holiday or token problem; stopping", flush=True)
                    break
        time.sleep(max(15, poll_seconds))
    print(f"PAPER_SESSION_END cycles_ok={ok} errors={fails}", flush=True)
    return {"ok": ok, "errors": fails}


def prune(db_path: Path) -> None:
    """Option-chain snapshots are only used within a session; drop older days to keep the cache small."""
    if not db_path.exists():
        return
    today = datetime.now(IST).date().isoformat()
    with sqlite3.connect(db_path) as con:
        n = con.execute("DELETE FROM option_snapshots WHERE substr(timestamp,1,10) < ?", (today,)).rowcount
        con.execute("DELETE FROM signal_diagnostics WHERE substr(candle_timestamp,1,10) < date(?, '-14 day')", (today,))
    with sqlite3.connect(db_path) as con:
        con.execute("VACUUM")
    print(f"Pruned {n} old option-chain rows; database is {db_path.stat().st_size / 1e6:.1f} MB", flush=True)


def export_ledger(db_path: Path, ledger_dir: Path) -> str:
    """Small CSVs safe to keep in git: paper trades, signals and today's engine events."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    if not db_path.exists():
        return "No database yet."
    today = datetime.now(IST).date().isoformat()
    with sqlite3.connect(db_path) as con:
        trades = pd.read_sql_query("SELECT * FROM trades WHERE mode='PAPER' ORDER BY opened_at", con)
        signals = pd.read_sql_query("SELECT signal_id,created_at,direction,entry_mode,level_name,level_price,"
                                    "spot_entry,spot_stop,spot_target,status,reason,strike,option_type,expiry,"
                                    "lots,quantity FROM signals ORDER BY created_at", con)
        events = pd.read_sql_query("SELECT * FROM engine_events WHERE substr(event_timestamp,1,10)=? ORDER BY id",
                                   con, params=(today,))
    trades.drop(columns=["payload"], errors="ignore").to_csv(ledger_dir / "paper_trades.csv", index=False)
    signals.to_csv(ledger_dir / "signals.csv", index=False)
    (ledger_dir / "events").mkdir(exist_ok=True)
    if not events.empty:
        events.to_csv(ledger_dir / "events" / f"{today}.csv", index=False)

    closed = trades[trades.status == "CLOSED"] if not trades.empty else trades
    lines = [f"# Paper ledger (updated {datetime.now(IST):%Y-%m-%d %H:%M} IST)", ""]
    if closed.empty:
        lines.append("No closed paper trades yet.")
    else:
        pnl = pd.to_numeric(closed.net_pnl, errors="coerce").fillna(0)
        lines += [f"- Closed trades: {len(closed)}",
                  f"- Win rate: {(pnl > 0).mean() * 100:.0f}%",
                  f"- Net P&L: ₹{pnl.sum():,.0f} (average ₹{pnl.mean():,.0f} per trade)",
                  f"- Worst trade: ₹{pnl.min():,.0f}"]
    todays = trades[trades.opened_at.astype(str).str.startswith(today)] if not trades.empty else trades
    lines += ["", f"## Today ({today})", ""]
    if todays.empty:
        lines.append("No paper trades today.")
    else:
        lines += ["| Opened | Contract | Qty | Entry | Exit | Reason | Net P&L |", "|---|---|---|---|---|---|---|"]
        for t in todays.itertuples():
            exit_px = f"{t.exit_price:.2f}" if pd.notna(t.exit_price) else "open"
            net = f"₹{t.net_pnl:,.0f}" if t.status == "CLOSED" else "-"
            lines.append(f"| {str(t.opened_at)[11:16]} | {t.instrument_key} | {t.quantity} | {t.entry_price:.2f} "
                         f"| {exit_px} | {t.exit_reason or '-'} | {net} |")
    summary = "\n".join(lines) + "\n"
    (ledger_dir / "README.md").write_text(summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-at", help="HH:MM IST; default 12:00 for a morning start, else 15:32")
    ap.add_argument("--poll-seconds", type=int, default=settings.poll_seconds)
    ap.add_argument("--ledger-dir", type=Path, default=Path("ledger"))
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    if settings.live_trading_enabled or settings.allow_live_orders or settings.trading_token:
        raise SystemExit("Refusing to run: this runner is paper only. Unset LIVE_TRADING_ENABLED, "
                         "ALLOW_LIVE_ORDERS and UPSTOX_ACCESS_TOKEN (use UPSTOX_ANALYTICS_TOKEN).")
    if not args.export_only:
        if not settings.market_data_token:
            raise SystemExit("UPSTOX_ANALYTICS_TOKEN is not set")
        stop = dtime.fromisoformat(args.stop_at) if args.stop_at else auto_stop(datetime.now(IST))
        run(stop, args.poll_seconds)
    db = Path(settings.db_path)
    prune(db)
    print(export_ledger(db, args.ledger_dir), flush=True)


if __name__ == "__main__":
    main()
