"""Compare strategy ideas against the current baseline on NIFTY 5-minute spot data.

Usage:
    python research/fetch_upstox_history.py --start 2023-01-01 --end 2025-12-31 --out data/history
    python research/backtest_ideas.py --data data/history --out results/ideas

Every variant uses the same causal rules as ``nifty_trader.backtest``: decide on a
completed 5-minute close, enter at the next bar's open, skip the entry if that open
already invalidated the setup, a stop wins a same-bar stop/target tie, and every
position is flat by 15:20 IST. Results are in spot points and R (multiples of the
initial spot risk). They are NOT option P&L: no premium, theta, IV or option spread.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nifty_trader.config import Settings  # noqa: E402
from nifty_trader.levels import build_levels  # noqa: E402
from nifty_trader.strategy import evaluate_signals  # noqa: E402

IST = "Asia/Kolkata"
WARMUP_BARS = 40  # previous-session bars kept for indicator warm-up

# name -> (strategy overrides, exit model)
VARIANTS: dict[str, tuple[dict, dict]] = {
    "baseline": ({}, {"kind": "fixed"}),
    "warmup_0930": ({"allow_prior_session_warmup": True}, {"kind": "fixed"}),
    "min_target_0.5atr": ({"min_target_atr_multiple": 0.5}, {"kind": "fixed"}),
    "min_target_1.0atr": ({"min_target_atr_multiple": 1.0}, {"kind": "fixed"}),
    "managed_exits": ({}, {"kind": "managed"}),
    "no_fvg_filter": ({"fvg_filter_enabled": False}, {"kind": "fixed"}),
    "no_sma_filter": ({"sma_filter_enabled": False}, {"kind": "fixed"}),
    "combined_top3": ({"allow_prior_session_warmup": True, "min_target_atr_multiple": 0.5},
                      {"kind": "managed"}),
}


def _ist(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    return ts.dt.tz_localize(IST) if ts.dt.tz is None else ts.dt.tz_convert(IST)


def load_history(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    candles = pd.read_csv(folder / "nifty_5m.csv")
    daily = pd.read_csv(folder / "nifty_daily.csv")
    for frame in (candles, daily):
        frame["timestamp"] = _ist(frame["timestamp"])
    candles = (candles.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True))
    t = candles.timestamp.dt.time
    candles = candles[(t >= time(9, 15)) & (t < time(15, 30))].reset_index(drop=True)
    return candles, daily.sort_values("timestamp").reset_index(drop=True)


def fast_levels(today: pd.DataFrame, prior_daily: pd.Series | None, cfg) -> pd.DataFrame:
    """Vectorised equivalent of ``build_levels`` for one session's bars (no manual levels).

    Checked against ``build_levels`` by ``--verify-levels``.
    """
    rows = []
    if prior_daily is not None:
        rows += [("PDH", prior_daily.high, "RESISTANCE"), ("PDL", prior_daily.low, "SUPPORT"),
                 ("PDC", prior_daily.close, "REFERENCE")]
    hhmm = today.timestamp.dt.strftime("%H:%M").to_numpy()
    opening = np.isin(hhmm, ["09:15", "09:20", "09:25"])
    if opening.sum() == 3:
        rows += [("ORH", today.high.to_numpy()[opening].max(), "RESISTANCE"),
                 ("ORL", today.low.to_numpy()[opening].min(), "SUPPORT")]
    L, R = cfg.pivot_left, cfg.pivot_right
    w = L + R + 1
    n = len(today)
    if n >= w:
        lo, hi = today.low.to_numpy(float), today.high.to_numpy(float)
        mins = ((today.timestamp - today.timestamp.iloc[0]).dt.total_seconds() // 60).to_numpy()
        ok = (sliding_window_view(np.diff(mins), w - 1) == 5).all(axis=1)
        lw, hw = sliding_window_view(lo, w), sliding_window_view(hi, w)
        centre_lo, centre_hi = lo[L:n - R], hi[L:n - R]
        is_low = ok & (lw.min(axis=1) == centre_lo) & ((lw == centre_lo[:, None]).sum(axis=1) == 1)
        is_high = ok & (hw.max(axis=1) == centre_hi) & ((hw == centre_hi[:, None]).sum(axis=1) == 1)
        for k in np.flatnonzero(is_low):
            rows.append((f"SWING_L_{k + L}", centre_lo[k], "SUPPORT"))
        for k in np.flatnonzero(is_high):
            rows.append((f"SWING_H_{k + L}", centre_hi[k], "RESISTANCE"))
    if not rows:
        return pd.DataFrame(columns=["name", "price", "side", "source", "timestamp"])
    df = pd.DataFrame(rows, columns=["name", "price", "side"])
    df["price"] = df.price.astype(float)
    df["source"], df["timestamp"] = "", None
    return df.drop_duplicates(subset=["name", "price"]).sort_values("price").reset_index(drop=True)


def _could_trigger(today: pd.DataFrame, levels: pd.DataFrame, cfg) -> bool:
    """Cheap pre-check: is any level close enough for a breakout or a retest?"""
    if len(today) < 2 or levels.empty:
        return False
    bar, prev = today.iloc[-1], today.iloc[-2]
    pad = float(cfg.breakout_buffer_points) + float(cfg.retest_tolerance_points)
    lo = min(float(prev.close), float(bar.low)) - pad
    hi = max(float(prev.close), float(bar.high)) + pad
    p = levels.price.to_numpy(float)
    return bool(((p >= lo) & (p <= hi)).any())


def _simulate_exit(day: pd.DataFrame, entry_i: int, direction: str, entry: float,
                   stop: float, target: float, atr: float, exit_cfg: dict) -> tuple[int, float, str]:
    """Return (exit index, R multiple, reason) for one position within one session."""
    sign = 1.0 if direction == "LONG" else -1.0
    risk = abs(entry - stop)
    managed = exit_cfg["kind"] == "managed"
    partial_r = exit_cfg.get("partial_at_r", 1.0)
    trail_atr = exit_cfg.get("trail_atr", 1.5)
    time_stop_bars = exit_cfg.get("time_stop_bars", 6)
    time_stop_min_r = exit_cfg.get("time_stop_min_r", 0.3)

    booked_r, remaining = 0.0, 1.0
    cur_stop, best = stop, entry
    partial_done = False
    for j in range(entry_i, len(day)):
        bar = day.iloc[j]
        o, h, lo, c = float(bar.open), float(bar.high), float(bar.low), float(bar.close)
        adverse, favourable = (lo, h) if sign > 0 else (h, lo)
        # 1) stop first (conservative); a gap through the stop fills at the open
        if (adverse - cur_stop) * sign <= 0:
            fill = o if (o - cur_stop) * sign < 0 else cur_stop
            return j, booked_r + remaining * (fill - entry) * sign / risk, "STOP" if not partial_done else "TRAIL"
        # 2) partial profit / full target
        if managed and not partial_done and (favourable - (entry + sign * partial_r * risk)) * sign >= 0:
            booked_r += 0.5 * partial_r
            remaining = 0.5
            partial_done = True
            cur_stop = entry  # breakeven on the runner
        if not managed and (favourable - target) * sign >= 0:
            fill = o if (o - target) * sign > 0 else target
            return j, (fill - entry) * sign / risk, "TARGET"
        # 3) update the trail on the close (applies from the next bar)
        if managed:
            best = max(best, c) if sign > 0 else min(best, c)
            if partial_done:
                trail = best - sign * trail_atr * atr
                cur_stop = max(cur_stop, trail) if sign > 0 else min(cur_stop, trail)
            bars_held = j - entry_i + 1
            if (not partial_done and bars_held >= time_stop_bars
                    and (c - entry) * sign / risk < time_stop_min_r):
                return j, (c - entry) * sign / risk, "TIME_STOP"
        # 4) session time exit
        end = pd.Timestamp(bar.timestamp) + pd.Timedelta(minutes=5)
        if end.time() >= time(15, 20):
            return j, booked_r + remaining * (c - entry) * sign / risk, "TIME_EXIT"
    last = day.iloc[-1]
    return len(day) - 1, booked_r + remaining * (float(last.close) - entry) * sign / risk, "DATA_END"


def run_day(args) -> tuple[list[dict], list[dict]]:
    """Backtest one session for one variant. Returns (trades, gate funnel rows)."""
    day, prior_tail, daily, cfg, exit_cfg = args
    trades, funnel = [], []
    warm = bool(getattr(cfg, "allow_prior_session_warmup", False))
    last_entry = time.fromisoformat(cfg.last_entry_time)
    traded_today = 0
    session_day = pd.Timestamp(day.timestamp.iloc[0]).date()
    prior = daily[daily.timestamp.dt.date < session_day]
    prior_daily = prior.iloc[-1] if not prior.empty else None
    used_signals: set[str] = set()
    i = 0
    while i < len(day) - 1:
        today = day.iloc[: i + 1]
        bar = today.iloc[-1]
        if (pd.Timestamp(bar.timestamp) + pd.Timedelta(minutes=5)).time() > last_entry:
            break
        hist = pd.concat([prior_tail, today], ignore_index=True) if warm else today
        if len(hist) < 20:
            i += 1
            continue
        levels = fast_levels(today, prior_daily, cfg)
        if not _could_trigger(today, levels, cfg):
            i += 1
            continue
        signals, _, ctx = evaluate_signals(hist, levels, cfg)
        for d in ctx.get("diagnostics", []):
            if d["mode"] != "-":
                funnel.append({"status": d["status"], "reason": d["reason"]})
        cand = next((s for s in signals if s["signal_id"] not in used_signals), None)
        if cand is None or traded_today >= cfg.max_trades_per_day:
            i += 1
            continue
        used_signals.add(cand["signal_id"])
        entry_i = i + 1
        entry = float(day.iloc[entry_i].open)
        direction = cand["direction"]
        level, stop, target = cand["level_price"], cand["spot_stop"], cand["spot_target"]
        buf = cfg.breakout_buffer_points
        ok = (entry > level + buf and stop < entry < target) if direction == "LONG" else \
             (entry < level - buf and target < entry < stop)
        if not ok:
            i += 1
            continue
        atr = float(ctx.get("atr_14") or abs(entry - stop))
        exit_i, r, reason = _simulate_exit(day, entry_i, direction, entry, stop, target, atr, exit_cfg)
        risk = abs(entry - stop)
        trades.append({
            "date": pd.Timestamp(bar.timestamp).date().isoformat(),
            "entry_time": pd.Timestamp(day.iloc[entry_i].timestamp).strftime("%H:%M"),
            "direction": direction, "mode": cand["entry_mode"], "level": cand["level_name"],
            "entry": entry, "stop": stop, "target": target, "risk_points": risk,
            "r": r, "points": r * risk, "exit_reason": reason,
        })
        traded_today += 1
        i = max(i + 1, exit_i + 1)
    return trades, funnel


def summarize(trades: pd.DataFrame, n_days: int) -> dict:
    if trades.empty:
        return {"trades": 0}
    wins, losses = trades[trades.r > 0], trades[trades.r < 0]
    gross_loss = -losses.r.sum()
    eq = trades.r.cumsum()
    return {
        "trades": int(len(trades)),
        "trades_per_month": round(len(trades) / max(n_days, 1) * 21, 1),
        "win_rate_pct": round(100 * (trades.r > 0).mean(), 1),
        "expectancy_r": round(trades.r.mean(), 3),
        "profit_factor": round(wins.r.sum() / gross_loss, 2) if gross_loss > 0 else None,
        "avg_win_r": round(wins.r.mean(), 2) if not wins.empty else None,
        "avg_loss_r": round(losses.r.mean(), 2) if not losses.empty else None,
        "net_points": round(trades.points.sum(), 1),
        "avg_risk_points": round(trades.risk_points.mean(), 1),
        "max_drawdown_r": round(float((eq - eq.cummax()).min()), 2),
        "first_entry_before_1100_pct": round(100 * (trades.entry_time < "11:00").mean(), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/ideas"))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify-levels", type=int, default=0, help="check N sessions against build_levels")
    args = ap.parse_args()
    candles, daily = load_history(args.data)
    sessions = [g.reset_index(drop=True) for _, g in candles.groupby(candles.timestamp.dt.date)]
    sessions = [s for s in sessions if len(s) >= 60]  # drop half/broken sessions
    if args.verify_levels:
        cfg0 = Settings()
        for s in sessions[1:args.verify_levels + 1]:
            prior = daily[daily.timestamp.dt.date < s.timestamp.iloc[0].date()]
            for i in range(1, len(s) + 1):
                a = build_levels(s.iloc[:i], daily, None, cfg0.pivot_left, cfg0.pivot_right)
                b = fast_levels(s.iloc[:i], prior.iloc[-1] if not prior.empty else None, cfg0)
                assert sorted(zip(a.name, a.price.round(4), a.side)) == sorted(zip(b.name, b.price.round(4), b.side)), (s.timestamp.iloc[i - 1], a, b)
        print(f"fast_levels matches build_levels on {args.verify_levels} sessions", flush=True)
    base_cfg = Settings()
    args.out.mkdir(parents=True, exist_ok=True)
    split = sessions[len(sessions) // 2].timestamp.iloc[0].date().isoformat()
    report = {"sessions": len(sessions), "first": str(sessions[0].timestamp.iloc[0].date()),
              "last": str(sessions[-1].timestamp.iloc[0].date()), "split_date": split, "variants": {}}
    for name in args.variants:
        overrides, exit_cfg = VARIANTS[name]
        cfg = replace(base_cfg, **{k: v for k, v in overrides.items() if hasattr(base_cfg, k)})
        for k, v in overrides.items():  # research-only flags not on Settings
            if not hasattr(base_cfg, k):
                object.__setattr__(cfg, k, v)
        jobs = [(s, sessions[k - 1].tail(WARMUP_BARS) if k else s.iloc[:0], daily, cfg, exit_cfg)
                for k, s in enumerate(sessions)]
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(run_day, jobs, chunksize=8))
        trades = pd.DataFrame([t for tr, _ in results for t in tr])
        funnel = pd.DataFrame([f for _, fu in results for f in fu])
        trades.to_csv(args.out / f"trades_{name}.csv", index=False)
        entry = {"all": summarize(trades, len(sessions))}
        if not trades.empty:
            half = len(sessions) // 2
            entry["first_half"] = summarize(trades[trades.date < split], half)
            entry["second_half"] = summarize(trades[trades.date >= split], len(sessions) - half)
            entry["by_exit_reason"] = trades.exit_reason.value_counts().to_dict()
        if not funnel.empty:
            filt = funnel[funnel.status == "FILTERED"].reason.str.split(r" \| ").explode()
            entry["triggers"] = int(len(funnel))
            entry["ready"] = int((funnel.status == "READY").sum())
            entry["filter_reasons"] = (filt.str.split(":").str[0].str.replace(r"Reward/risk .*", "Reward/risk below minimum", regex=True)
                                       .value_counts().to_dict())
        report["variants"][name] = entry
        print(name, json.dumps(entry["all"]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
