from __future__ import annotations

import importlib.util
import sqlite3
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from nifty_trader.db import Store

IST = ZoneInfo("Asia/Kolkata")
spec = importlib.util.spec_from_file_location("paper_session", Path(__file__).resolve().parents[1] / "scripts" / "paper_session.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def test_auto_stop_hands_over_at_noon():
    assert ps.auto_stop(datetime(2026, 12, 2, 8, 7, tzinfo=IST)) == time(12, 0)
    assert ps.auto_stop(datetime(2026, 12, 2, 12, 1, tzinfo=IST)) == time(15, 32)


def test_prune_and_export_ledger(tmp_path):
    db = tmp_path / "t.sqlite3"
    store = Store(db)
    today = datetime.now(IST).date().isoformat()
    with sqlite3.connect(db) as con:
        for ts in ("2020-01-01T10:00:00+05:30", f"{today}T10:00:00+05:30"):
            con.execute("INSERT INTO option_snapshots(timestamp,expiry,instrument_key,option_type,strike) "
                        "VALUES(?,?,?,?,?)", (ts, "2026-12-08", f"PE-{ts}", "PE", 26000))
    store.save_trade({"trade_id": "t1", "signal_id": "s1", "mode": "PAPER", "direction": "SHORT",
                      "instrument_key": "PE26100", "expiry": "2026-12-08", "entry_price": 160.5,
                      "quantity": 130, "lot_size": 65, "spot_entry": 26000, "spot_stop": 26050,
                      "spot_target": 25950, "premium_stop": 64, "status": "CLOSED",
                      "opened_at": f"{today}T09:51:00+05:30", "exit_price": 180, "exit_reason": "trail_stop",
                      "net_pnl": 2335.0, "payload": "{}"})
    ps.prune(db)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM option_snapshots").fetchone()[0] == 1
    summary = ps.export_ledger(db, tmp_path / "ledger")
    assert "Closed trades: 1" in summary and "PE26100" in summary and "trail_stop" in summary
    assert (tmp_path / "ledger" / "paper_trades.csv").exists()
    assert "payload" not in (tmp_path / "ledger" / "paper_trades.csv").read_text().splitlines()[0]
