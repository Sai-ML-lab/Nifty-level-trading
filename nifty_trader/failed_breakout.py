"""Morning failed-breakout short: signal, put selection, sizing and managed exit.

PAPER ONLY. Signals from this module carry ``entry_mode == "FAILED_BREAKOUT"`` and
``paper_only == True``; the live staging path rejects them.

Rule (frozen from research/frozen_rule.py, family E1 with exit P1_trail2):

* A completed 5-minute candle closes more than the breakout buffer above a key
  resistance/reference level (ORH, PDH or PDC) after the previous close was at or below it.
* Within ``fb_window_bars`` candles it closes more than the buffer back below the level.
* The next bar (our entry) starts before ``fb_last_entry_time`` (10:30 IST).
* Base risk = (highest high since the breakout + buffer) - entry; must exceed 1 point,
  and the entry must be below the level. The stop is widened to
  entry + ``fb_stop_multiplier`` x base risk.
* Exit: book half at ``fb_partial_r`` R, move the stop to breakeven, then trail the
  rest ``fb_trail_atr`` x ATR(14) above the lowest close. Flat by 15:20.

Breakout tracking replays the whole session on every poll, using the levels as they
stood at each candle (swing pivots included, as in the research), so the result does
not depend on the engine having been running all morning.
"""
from __future__ import annotations

import hashlib
import math
from datetime import time

import numpy as np
import pandas as pd

from .levels import build_levels
from .option_chain import add_option_quality_metrics
from .risk import SizeDecision

ENTRY_MODE = "FAILED_BREAKOUT"
KEY_LEVELS = {"ORH", "ORL", "PDH", "PDL", "PDC"}


def _level_type(name: str) -> str:
    parts = str(name).rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else str(name)


def warm_atr(today: pd.DataFrame, prior_tail: pd.DataFrame | None = None, period: int = 14) -> np.ndarray:
    """ATR(14) for each of today's bars, warmed up on the previous session's last bars."""
    frames = [prior_tail[["high", "low", "close"]]] if prior_tail is not None and not prior_tail.empty else []
    frame = pd.concat(frames + [today[["high", "low", "close"]]], ignore_index=True).astype(float)
    prev = frame.close.shift(1)
    tr = pd.concat([frame.high - frame.low, (frame.high - prev).abs(), (frame.low - prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean().to_numpy()
    return atr[len(frame) - len(today):]


def _failures(today: pd.DataFrame, daily: pd.DataFrame, cfg) -> list[dict]:
    """Replay the session; return every failed breakout (both directions) by bar."""
    buf = float(cfg.breakout_buffer_points)
    w = int(cfg.fb_window_bars)
    closes = today.close.to_numpy(float)
    highs = today.high.to_numpy(float)
    lows = today.low.to_numpy(float)
    pending: list[dict] = []
    fired_events: list[dict] = []
    for k in range(1, len(today)):
        levels = build_levels(today.iloc[: k + 1], daily, None, cfg.pivot_left, cfg.pivot_right)
        c, pc = closes[k], closes[k - 1]
        keep, fired = [], None
        for b in pending:
            if b["up"]:
                b["ext"] = max(b["ext"], highs[k])
                failed = c < b["L"] - buf
            else:
                b["ext"] = min(b["ext"], lows[k])
                failed = c > b["L"] + buf
            if failed and fired is None:
                fired = b
            elif not failed and k - b["j"] < w:
                keep.append(b)
        pending = keep
        if fired is not None:
            fired_events.append(dict(fired, k=k))
        for lv in levels.itertuples(index=False):
            L, side = float(lv.price), str(lv.side).upper()
            up = side in {"RESISTANCE", "REFERENCE"} and pc <= L + buf < c
            dn = side in {"SUPPORT", "REFERENCE"} and pc >= L - buf > c
            if (up or dn) and not any(abs(b["L"] - L) < 1e-9 for b in pending):
                pending.append({"up": up, "L": L, "name": str(lv.name), "j": k,
                                "ext": highs[k] if up else lows[k]})
    return fired_events


def evaluate_failed_breakout(candles: pd.DataFrame, daily: pd.DataFrame, cfg,
                             prior_tail: pd.DataFrame | None = None) -> tuple[list[dict], dict]:
    """Return ([signal] or [], diagnostic) for the newest completed candle of the session."""
    diag = {"strategy": ENTRY_MODE, "status": "NO_TRIGGER", "reason": ""}
    if candles.empty or len(candles) < 2:
        diag["reason"] = "Not enough candles"
        return [], diag
    today = candles.sort_values("timestamp").reset_index(drop=True)
    session = pd.Timestamp(today.timestamp.iloc[-1]).date()
    today = today[today.timestamp.map(lambda x: pd.Timestamp(x).date()) == session].reset_index(drop=True)
    k = len(today) - 1
    bar = today.iloc[k]
    stamp = pd.Timestamp(bar.timestamp)
    try:
        last_entry = time.fromisoformat(str(cfg.fb_last_entry_time))
    except ValueError:
        last_entry = time(10, 30)
    if (stamp + pd.Timedelta(minutes=5)).time() >= last_entry:
        diag["reason"] = f"Entry window closed (entries only before {last_entry:%H:%M})"
        return [], diag
    fired = [e for e in _failures(today, daily, cfg) if e["k"] == k]
    if not fired:
        diag["reason"] = "No failed breakout on this candle"
        return [], diag
    e = fired[0]
    name = _level_type(e["name"])
    if not e["up"]:
        diag.update(status="FILTERED", reason=f"Failed breakdown of {name}: long side is not part of this rule")
        return [], diag
    if name not in KEY_LEVELS:
        diag.update(status="FILTERED", reason=f"Failed breakout of {e['name']}: not a key level")
        return [], diag
    buf = float(cfg.breakout_buffer_points)
    entry = float(bar.close)
    base_stop = e["ext"] + buf
    base = base_stop - entry
    if base <= 1.0 or entry >= e["L"]:
        diag.update(status="FILTERED", reason="Stop distance too small or price not below the level")
        return [], diag
    risk = base * float(cfg.fb_stop_multiplier)
    stop = entry + risk
    partial_target = entry - float(cfg.fb_partial_r) * risk
    atr = float(warm_atr(today, prior_tail)[k])
    atr_source = "atr14"
    if not math.isfinite(atr) or atr <= 0:
        atr, atr_source = risk, "risk_fallback"
    raw_id = f"{stamp.isoformat()}|SHORT|{ENTRY_MODE}|{e['name']}|{e['L']:.2f}"
    signal = {
        "signal_id": hashlib.sha256(raw_id.encode()).hexdigest()[:20],
        "created_at": stamp.isoformat(), "session_date": session.isoformat(),
        "direction": "SHORT", "entry_mode": ENTRY_MODE, "level_name": e["name"],
        "level_price": float(e["L"]), "spot_entry": entry, "spot_stop": stop,
        "spot_target": partial_target, "reward_risk": float(cfg.fb_partial_r),
        "status": "READY", "paper_only": True,
        "reason": (f"PAPER ONLY failed breakout: closed above {e['name']} {e['L']:.2f} and back below "
                   f"within {int(cfg.fb_window_bars)} bars; stop {stop:.2f} ({cfg.fb_stop_multiplier:g}x), "
                   f"half off at {partial_target:.2f} (1R), then {cfg.fb_trail_atr:g} ATR trail"),
        "exit_plan": {"kind": "partial_trail", "entry": entry, "stop": stop, "risk": risk,
                      "partial_target": partial_target, "partial_r": float(cfg.fb_partial_r),
                      "trail_atr": float(cfg.fb_trail_atr), "atr": atr, "atr_source": atr_source,
                      "breakout_extreme": float(e["ext"])},
    }
    diag.update(status="READY", reason=signal["reason"])
    return [signal], diag


def replay_exit(plan: dict, bars: pd.DataFrame) -> dict:
    """Walk completed bars after entry (short). Stop is checked before the partial on each bar."""
    entry, stop = float(plan["entry"]), float(plan["stop"])
    part_px = float(plan["partial_target"])
    trail = float(plan["trail_atr"]) * float(plan["atr"])
    cur, best, part_bar = stop, entry, None
    for b in bars.itertuples(index=False):
        ts = pd.Timestamp(b.timestamp).isoformat()
        if float(b.high) >= cur:
            reason = "spot_stop" if part_bar is None else ("breakeven_stop" if cur >= entry else "trail_stop")
            return {"partial_bar": part_bar, "exit_reason": reason, "exit_bar": ts, "current_stop": cur}
        if part_bar is None and float(b.low) <= part_px:
            part_bar = ts
            cur = min(cur, entry)
        best = min(best, float(b.close))
        if part_bar is not None:
            cur = min(cur, best + trail)
    return {"partial_bar": part_bar, "exit_reason": None, "exit_bar": None, "current_stop": cur}


def choose_put(expiry_chains: dict[str, pd.DataFrame], spot: float, cfg, as_of=None) -> dict | None:
    """Front weekly put nearest spot + FB_PUT_ITM_POINTS that passes quote/liquidity filters."""
    if not expiry_chains or not (spot > 0):
        return None
    as_of_ts = pd.Timestamp(as_of or pd.Timestamp.now(tz="Asia/Kolkata"))
    as_of_ts = as_of_ts.tz_localize("Asia/Kolkata") if as_of_ts.tzinfo is None else as_of_ts.tz_convert("Asia/Kolkata")
    live = sorted(e for e in expiry_chains if pd.Timestamp(e).date() >= as_of_ts.date())
    if not live:
        return None
    expiry = live[0]
    frame = expiry_chains[expiry]
    if frame is None or frame.empty:
        return None
    puts = add_option_quality_metrics(frame[frame.option_type == "PE"], cfg)
    target = float(spot) + float(cfg.fb_put_itm_points)
    puts["target_distance"] = (puts.strike - target).abs()
    ok = puts[puts.quote_valid & puts.premium_ok & puts.spread_ok & puts.volume_ok & puts.oi_ok
              & puts.target_distance.le(50.0)]
    if ok.empty:
        return None
    row = ok.sort_values(["target_distance", "spread_pct"]).iloc[0].to_dict()
    row["expiry"] = str(expiry)
    row["dte"] = (pd.Timestamp(expiry).date() - as_of_ts.date()).days
    return row


def size_put(*, premium: float, lot_size: int, spot_risk_points: float, delta: float, cfg) -> SizeDecision:
    """Lots so that a full spot stop (risk x |delta|) plus charges stays within the FB budget."""
    if not (premium > 0) or lot_size <= 0 or not (spot_risk_points > 0):
        return SizeDecision(False, reason="Invalid premium, lot size or stop distance")
    d = abs(float(delta or 0.0))
    d = min(1.0, max(d, 0.5))  # missing or tiny deltas are budgeted at 0.5
    per_lot_risk = spot_risk_points * d * lot_size + float(getattr(cfg, "estimated_round_trip_cost_per_lot", 0.0))
    per_lot_value = premium * lot_size
    lots = min(int(cfg.fb_max_lots), int(cfg.fb_risk_per_trade_inr // per_lot_risk),
               int(cfg.fb_max_position_value_inr // per_lot_value))
    if lots < 1:
        return SizeDecision(False, reason=(f"Cannot size one lot: modelled stop loss ₹{per_lot_risk:,.0f}, "
                                            f"premium value ₹{per_lot_value:,.0f} per lot"))
    return SizeDecision(True, lots=lots, quantity=lots * lot_size, estimated_risk=lots * per_lot_risk,
                        position_value=lots * per_lot_value, maximum_premium_loss=lots * per_lot_value,
                        reason="Within FB paper risk and value limits")
