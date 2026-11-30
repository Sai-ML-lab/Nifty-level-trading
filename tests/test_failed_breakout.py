from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from nifty_trader import failed_breakout as fb
from nifty_trader.db import Store
from nifty_trader.execution import (close_paper_trade, partial_close_paper_trade, stage_fb_paper_trade,
                                    stage_live_order)


def cfg(**overrides):
    values = dict(
        pivot_left=3, pivot_right=3, breakout_buffer_points=2.0,
        fb_enabled=True, fb_window_bars=3, fb_last_entry_time="10:30", fb_stop_multiplier=2.5,
        fb_partial_r=1.0, fb_trail_atr=2.0, fb_put_itm_points=100.0, fb_max_lots=2,
        fb_risk_per_trade_inr=5000.0, fb_max_position_value_inr=40000.0, fb_premium_backstop_pct=0.6,
        min_premium_inr=30, max_premium_inr=500, max_spread_pct=0.08, min_option_volume=100,
        min_option_oi=1000, option_moneyness_pct=0.01, slippage_points=0.5, estimated_round_trip_cost_per_lot=100,
        live_is_armed=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


DAILY = pd.DataFrame([{"timestamp": pd.Timestamp("2026-11-26", tz="Asia/Kolkata"),
                       "open": 25950, "high": 26000, "low": 25900, "close": 25960, "volume": 0}])


def session(closes, start="2026-11-27 09:15"):
    """Bars with small wicks; high = max(open, close) + 1, low = min(open, close) - 1."""
    ts = pd.date_range(pd.Timestamp(start, tz="Asia/Kolkata"), periods=len(closes), freq="5min")
    rows, prev = [], closes[0]
    for t, c in zip(ts, closes):
        rows.append({"timestamp": t, "open": prev, "high": max(prev, c) + 1, "low": min(prev, c) - 1,
                     "close": c, "volume": 0})
        prev = c
    return pd.DataFrame(rows)


# PDH = 26000. Bars 0-3 under it, bar 4 (09:35) closes 26010 (> PDH + 2), bar 5 26005,
# bar 6 (09:45) closes 25990 (< PDH - 2): failed breakout on bar 6.
CLOSES = [25960, 25970, 25975, 25980, 26010, 26005, 25990]


def test_failed_breakout_of_pdh_gives_short_signal_with_wide_stop():
    sigs, diag = fb.evaluate_failed_breakout(session(CLOSES), DAILY, cfg())
    assert diag["status"] == "READY"
    sig = sigs[0]
    assert sig["direction"] == "SHORT" and sig["entry_mode"] == fb.ENTRY_MODE and sig["paper_only"]
    assert sig["level_name"] == "PDH"
    extreme = 26011.0  # bar 4 high (26010 + 1)
    base = extreme + 2 - 25990
    assert abs(sig["spot_stop"] - (25990 + 2.5 * base)) < 1e-9
    assert abs(sig["spot_target"] - (25990 - 2.5 * base)) < 1e-9
    assert sig["exit_plan"]["atr_source"] == "risk_fallback"  # no warm-up bars given


def test_no_signal_before_the_failure_bar_or_after_entry_window():
    assert fb.evaluate_failed_breakout(session(CLOSES[:-1]), DAILY, cfg())[0] == []
    late = session(CLOSES, start="2026-11-27 09:50")  # failure bar 10:20 -> entry 10:25: allowed
    assert fb.evaluate_failed_breakout(late, DAILY, cfg())[0]
    later = session(CLOSES, start="2026-11-27 09:55")  # failure bar 10:25 -> entry 10:30: too late
    sigs, diag = fb.evaluate_failed_breakout(later, DAILY, cfg())
    assert sigs == [] and "window" in diag["reason"]


def test_failure_after_window_is_ignored():
    slow = [25960, 25970, 25975, 25980, 26010, 26006, 26005, 26004, 25990]  # 4 bars later
    assert fb.evaluate_failed_breakout(session(slow), DAILY, cfg())[0] == []


def test_failed_breakdown_long_side_is_filtered():
    closes = [25960, 25950, 25940, 25920, 25890, 25895, 25910]  # breaks PDL 25900, back above
    sigs, diag = fb.evaluate_failed_breakout(session(closes), DAILY, cfg())
    assert sigs == [] and diag["status"] == "FILTERED"


def test_warm_atr_uses_prior_session():
    today = session(CLOSES)
    prior = session([25900 + i for i in range(20)], start="2026-11-26 13:50")
    atr = fb.warm_atr(today, prior)
    assert len(atr) == len(today) and pd.notna(atr[-1])
    assert pd.isna(fb.warm_atr(today, None)[-1])


def _bars(rows):
    ts = pd.date_range(pd.Timestamp("2026-11-27 10:00", tz="Asia/Kolkata"), periods=len(rows), freq="5min")
    return pd.DataFrame([{"timestamp": t, "high": h, "low": l, "close": c} for t, (h, l, c) in zip(ts, rows)])


PLAN = {"entry": 100.0, "stop": 110.0, "risk": 10.0, "partial_target": 90.0, "trail_atr": 2.0, "atr": 3.0}


def test_replay_exit_stop_before_partial():
    state = fb.replay_exit(PLAN, _bars([(105, 95, 98), (111, 97, 109)]))
    assert state["exit_reason"] == "spot_stop" and state["partial_bar"] is None


def test_replay_exit_partial_then_trail():
    # partial at 90 on bar 0, best close 85 -> trail 85 + 6 = 91; bar 2 high 92 hits the trail
    state = fb.replay_exit(PLAN, _bars([(101, 89, 92), (93, 84, 85), (92, 86, 90)]))
    assert state["partial_bar"] is not None and state["exit_reason"] == "trail_stop"
    assert abs(state["current_stop"] - 91.0) < 1e-9


def test_replay_exit_partial_then_breakeven():
    state = fb.replay_exit(PLAN, _bars([(101, 89, 99), (100.5, 95, 99)]))
    assert state["exit_reason"] == "breakeven_stop"


def _chain(spot=26000.0):
    rows = []
    for k in range(25800, 26301, 50):
        prem = max(k - spot, 0) + 60
        rows.append({"expiry": "2026-12-01", "strike": float(k), "option_type": "PE",
                     "instrument_key": f"PE{k}", "ltp": prem, "bid": prem - 0.5, "ask": prem + 0.5,
                     "volume": 5000, "oi": 50000, "spot": spot, "delta": -0.6, "lot_size": 65})
    next_week = [dict(r, expiry="2026-12-08", instrument_key=r["instrument_key"] + "N") for r in rows]
    return {"2026-12-01": pd.DataFrame(rows), "2026-12-08": pd.DataFrame(next_week)}


def test_choose_put_front_weekly_100_itm_and_atm():
    now = pd.Timestamp("2026-11-30 09:50", tz="Asia/Kolkata")
    itm = fb.choose_put(_chain(), 26000.0, cfg(), as_of=now)
    assert itm["expiry"] == "2026-12-01" and itm["strike"] == 26100.0
    atm = fb.choose_put(_chain(), 26000.0, cfg(fb_put_itm_points=0.0), as_of=now)
    assert atm["strike"] == 26000.0


def test_size_put_budgets_spot_stop_times_delta():
    ok = fb.size_put(premium=160, lot_size=65, spot_risk_points=30, delta=-0.6, cfg=cfg())
    assert ok.allowed and ok.lots == 2  # 30*0.6*65+100 = 1,270 per lot
    capped = fb.size_put(premium=400, lot_size=65, spot_risk_points=30, delta=-0.6, cfg=cfg())
    assert capped.lots == 1  # 26,000 per lot value vs 40,000 cap
    blocked = fb.size_put(premium=160, lot_size=65, spot_risk_points=200, delta=-0.6, cfg=cfg())
    assert not blocked.allowed


def test_fb_signal_cannot_be_staged_live_even_when_armed(tmp_path):
    store = Store(tmp_path / "fb.sqlite")
    sigs, _ = fb.evaluate_failed_breakout(session(CLOSES), DAILY, cfg())
    option = {"instrument_key": "PE26100", "expiry": "2026-12-01", "ask": 160, "bid": 159,
              "option_type": "PE", "lot_size": 65}
    out = stage_live_order(sigs[0], option, 65, cfg(), store)
    assert out["status"] == "REJECTED" and "paper only" in out["reason"]
    assert store.pending_orders().empty


def test_fb_paper_trade_partial_then_final_close_pnl(tmp_path):
    store = Store(tmp_path / "fb.sqlite")
    c = cfg()
    sig = fb.evaluate_failed_breakout(session(CLOSES), DAILY, c)[0][0]
    option = {"instrument_key": "PE26100", "expiry": "2026-12-01", "ask": 160, "bid": 159,
              "option_type": "PE", "lot_size": 65, "delta": -0.6}
    sizing = fb.size_put(premium=160.5, lot_size=65, spot_risk_points=sig["exit_plan"]["risk"], delta=-0.6, cfg=c)
    out = stage_fb_paper_trade(sig, option, sizing, c, store)
    assert out["status"] == "OPEN" and out["trade"]["quantity"] == 130
    assert stage_fb_paper_trade(sig, option, sizing, c, store)["status"] == "ALREADY_EXISTS"
    trade = store.open_trades("PAPER").iloc[0].to_dict()
    assert json.loads(trade["payload"])["paper_only"] is True
    partial_close_paper_trade(trade, 180.5, 1, "partial_target_1r", c, store)
    trade = store.open_trades("PAPER").iloc[0].to_dict()
    assert int(trade["quantity"]) == 65
    result = close_paper_trade(trade, 170.5, "trail_stop", c, store)
    # (180 - 160.5) * 65 + (170 - 160.5) * 65 - 2 lots x 100
    assert abs(result["net_pnl"] - ((19.5 + 9.5) * 65 - 200)) < 1e-6
    assert store.open_trades("PAPER").empty


def test_engine_manages_fb_trade_partial_then_trail_exit(tmp_path):
    from nifty_trader.engine import TradingEngine
    c = cfg(data_dir=str(tmp_path))
    store = Store(tmp_path / "fb.sqlite")
    engine = TradingEngine(cfg=c, store=store, client=object())
    sig = fb.evaluate_failed_breakout(session(CLOSES), DAILY, c)[0][0]
    sig["exit_plan"]["atr"] = 3.0
    option = {"instrument_key": "PE26100", "expiry": "2026-12-01", "ask": 160, "bid": 159,
              "option_type": "PE", "lot_size": 65}
    sizing = fb.size_put(premium=160.5, lot_size=65, spot_risk_points=sig["exit_plan"]["risk"], delta=-0.6, cfg=c)
    trade = stage_fb_paper_trade(sig, option, sizing, c, store)["trade"]
    trade["opened_at"] = "2026-11-27T09:51:00+05:30"
    plan = sig["exit_plan"]
    entry, risk = plan["entry"], plan["risk"]
    # bar 09:55 reaches 1R, 10:00 makes a lower close, 10:05 rallies through the trail
    bars = pd.DataFrame([
        {"timestamp": pd.Timestamp("2026-11-27 09:50", tz="Asia/Kolkata"), "high": entry + 1, "low": entry - 1, "close": entry},
        {"timestamp": pd.Timestamp("2026-11-27 09:55", tz="Asia/Kolkata"), "high": entry, "low": entry - risk - 1, "close": entry - risk},
        {"timestamp": pd.Timestamp("2026-11-27 10:00", tz="Asia/Kolkata"), "high": entry - risk, "low": entry - risk - 20, "close": entry - risk - 15},
    ])
    now = pd.Timestamp("2026-11-27 10:01", tz="Asia/Kolkata")
    payload = json.loads(trade["payload"])
    events = engine._manage_fb_paper_trade(dict(trade), payload, bars, 190.0, now)
    assert [e["type"] for e in events] == ["PAPER_PARTIAL_EXIT"]
    open_trade = store.open_trades("PAPER").iloc[0].to_dict()
    assert int(open_trade["quantity"]) == 65
    trail_stop = entry - risk - 15 + 2 * plan["atr"]
    bars = pd.concat([bars, pd.DataFrame([{"timestamp": pd.Timestamp("2026-11-27 10:05", tz="Asia/Kolkata"),
                                           "high": trail_stop + 1, "low": entry - risk - 10, "close": trail_stop}])])
    open_trade["opened_at"] = trade["opened_at"]
    events = engine._manage_fb_paper_trade(open_trade, json.loads(open_trade["payload"]), bars, 185.0,
                                           pd.Timestamp("2026-11-27 10:11", tz="Asia/Kolkata"))
    assert [e["type"] for e in events] == ["PAPER_EXIT"] and events[0]["reason"] == "trail_stop"
    closed = store.trades().iloc[0]
    assert closed.status == "CLOSED"
    assert abs(closed.net_pnl - ((189.5 - 160.5) * 65 + (184.5 - 160.5) * 65 - 200)) < 1e-6


class _FakeClient:
    def __init__(self, candles):
        self.candles = candles

    def intraday_candles(self, instrument_key, interval):
        return self.candles.copy()

    def historical_candles(self, instrument_key, start, end, unit, interval):
        return DAILY.copy() if unit == "days" else pd.DataFrame()

    def option_contracts(self, instrument_key):
        return [{"expiry": "2026-12-01", "instrument_key": f"{t}{k}", "lot_size": 65}
                for k in range(25800, 26301, 50) for t in ("CE", "PE")]

    def option_chain(self, instrument_key, expiry):
        rows = []
        for k in range(25800, 26301, 50):
            prem = max(k - 25990, 0) + 60
            md = {"ltp": prem, "volume": 5000, "oi": 50000, "prev_oi": 40000,
                  "bid_price": prem - 0.5, "ask_price": prem + 0.5}
            rows.append({"expiry": expiry, "strike_price": k, "underlying_spot_price": 25990,
                         "call_options": {"instrument_key": f"CE{k}", "market_data": md},
                         "put_options": {"instrument_key": f"PE{k}", "market_data": md,
                                         "option_greeks": {"delta": -0.6}}})
        return rows


def test_engine_run_once_opens_one_paper_put_for_failed_breakout(tmp_path, monkeypatch):
    from nifty_trader.engine import TradingEngine
    import nifty_trader.risk as risk
    monkeypatch.setattr(risk, "market_is_open", lambda now=None: True)
    c = cfg(data_dir=str(tmp_path / "data"), db_path=str(tmp_path / "e.sqlite"),
            instrument_key="NSE_INDEX|Nifty 50", rsi_period=14, sma_filter_enabled=False,
            fvg_filter_enabled=False, rsi_divergence_required=False, immediate_entry_enabled=True,
            retest_entry_enabled=True, retest_bars=3, retest_tolerance_points=8.0,
            atr_stop_multiplier=1.0, min_reward_risk=1.0, stale_data_seconds=180,
            max_signal_age_seconds=180, last_entry_time="15:00", max_trades_per_day=2,
            max_daily_loss_inr=2000, live_is_armed=False)
    engine = TradingEngine(c, store=Store(c.db_path), client=_FakeClient(session(CLOSES)))
    now = pd.Timestamp("2026-11-27 09:50:10", tz="Asia/Kolkata")
    out = engine.run_once(now=now.to_pydatetime(), execute_paper=True)
    fb_sigs = [s for s in out["signals"] if s["entry_mode"] == fb.ENTRY_MODE]
    assert len(fb_sigs) == 1 and fb_sigs[0]["status"] == "READY", fb_sigs
    trades = engine.store.open_trades("PAPER")
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t.instrument_key == "PE26100" and int(t.quantity) == 130
    assert out["indicator_context"]["failed_breakout"]["status"] == "READY"
    with pytest.raises(ValueError):
        engine.prepare_live_order(fb_sigs[0]["signal_id"])
    # The next poll on the same candle must not open a second position.
    engine.run_once(now=(now + pd.Timedelta(seconds=60)).to_pydatetime(), execute_paper=True)
    assert len(engine.store.trades()) == 1


def test_engine_ignores_failed_breakout_when_disabled(tmp_path, monkeypatch):
    from nifty_trader.engine import TradingEngine
    import nifty_trader.risk as risk
    monkeypatch.setattr(risk, "market_is_open", lambda now=None: True)
    c = cfg(fb_enabled=False, data_dir=str(tmp_path / "data"), instrument_key="NSE_INDEX|Nifty 50",
            rsi_period=14, sma_filter_enabled=False, fvg_filter_enabled=False, rsi_divergence_required=False,
            immediate_entry_enabled=True, retest_entry_enabled=True, retest_bars=3, retest_tolerance_points=8.0,
            atr_stop_multiplier=1.0, min_reward_risk=1.0, stale_data_seconds=180, max_signal_age_seconds=180,
            last_entry_time="15:00", max_trades_per_day=2, max_daily_loss_inr=2000, live_is_armed=False)
    engine = TradingEngine(c, store=Store(tmp_path / "e.sqlite"), client=_FakeClient(session(CLOSES)))
    out = engine.run_once(now=pd.Timestamp("2026-11-27 09:50:10", tz="Asia/Kolkata").to_pydatetime())
    assert "failed_breakout" not in out["indicator_context"]
    assert engine.store.trades().empty
