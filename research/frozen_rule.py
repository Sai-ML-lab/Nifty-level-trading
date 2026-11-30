"""Stress-test the morning failed-breakout short: exits, other indices, option P&L.

    # NIFTY: exits ranked on 2023-25, confirmed on 2022 / 2026, plus option model
    python research/frozen_rule.py --data data/history data/holdout2022 data/holdout2026 \
        --names is_2023_2025 oos_2022 oos_2026 --scale 1 --options --out results/frozen_nifty
    # Other indices: the same frozen rule, no re-tuning (buffer and cost scaled by price)
    python research/frozen_rule.py --data data/banknifty --names banknifty_2022_2026 --out results/frozen_banknifty

Entry families (from the earlier sweeps, frozen):
  E1  failed upside breakout of a key level (ORH/PDH/PDC...) within 3 bars, entry before 10:30, SHORT
  E2  same within 2 bars, entry before 11:30, SHORT
  E1L / E2L  the LONG mirrors, for comparison only
Stop = breakout extreme + buffer, widened by stop_mult. Cost = 2 points x scale per trade.

Option model (NIFTY only, needs vix_daily.csv): Black-Scholes with the previous day's
India VIX as IV, weekly expiry (Thursday before 2025-09-01, Tuesday after; holidays
ignored), 6.5% rate, slippage max(0.5 pt, 0.5% of premium) per leg per side, Rs 60 charges
per leg round trip, 75 units per lot. VIX is a 30-day ATM index, so skew, intraday IV moves
and expiry-day IV behaviour are not captured: treat option results as rough estimates.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest_ideas import WARMUP_BARS, load_history  # noqa: E402
from nifty_trader.config import Settings  # noqa: E402
from sweep import KEY_LEVELS, day_events  # noqa: E402

FAMILIES = {
    "E1": {"w": 3, "before": "10:30", "direction": "SHORT"},
    "E2": {"w": 2, "before": "11:30", "direction": "SHORT"},
    "E1L": {"w": 3, "before": "10:30", "direction": "LONG"},
    "E2L": {"w": 2, "before": "11:30", "direction": "LONG"},
}
EXITS = {
    "T1": {"target_r": 1.0},
    "T0.75": {"target_r": 0.75},
    "T1.25": {"target_r": 1.25},
    "T1_BE0.5": {"target_r": 1.0, "be_at_r": 0.5},
    "T1_clock1130": {"target_r": 1.0, "clock": "11:30"},
    "T1_clock1230": {"target_r": 1.0, "clock": "12:30"},
    "P0.5_T1.5": {"partial_r": 0.5, "target_r": 1.5},
    "P0.5_trail1.5": {"partial_r": 0.5, "trail_atr": 1.5},
    "P1_trail1": {"partial_r": 1.0, "trail_atr": 1.0},
    "P1_trail1.5": {"partial_r": 1.0, "trail_atr": 1.5},
    "P1_trail2": {"partial_r": 1.0, "trail_atr": 2.0},
    "trail1.5_only": {"trail_atr": 1.5},
    "trail2_only": {"trail_atr": 2.0},
}
STOP_MULTS = (2.0, 2.5)
LOT = 75
RATE = 0.065


# ---------------------------------------------------------------- exits -----
def simulate(o, h, l, c, hhmm, i0, sign, entry, stop, atr, ex) -> list[tuple[float, int, float]]:
    """Return exit legs [(fraction, bar index, exit price)]."""
    risk = (entry - stop) * sign
    target = entry + sign * ex["target_r"] * risk if ex.get("target_r") else None
    partial = ex.get("partial_r")
    trail = ex.get("trail_atr")
    be_at = ex.get("be_at_r")
    clock = ex.get("clock", "15:15")  # 15:15 bar ends 15:20
    legs, rem, cur, best, part_done = [], 1.0, stop, entry, False
    for j in range(i0, len(o)):
        adverse = l[j] if sign > 0 else h[j]
        fav = h[j] if sign > 0 else l[j]
        if (adverse - cur) * sign <= 0:
            fill = o[j] if (o[j] - cur) * sign < 0 else cur
            legs.append((rem, j, fill))
            return legs
        if partial and not part_done and (fav - (entry + sign * partial * risk)) * sign >= 0:
            legs.append((0.5, j, entry + sign * partial * risk))
            rem, part_done = 0.5, True
            cur = max(cur, entry) if sign > 0 else min(cur, entry)
        if target is not None and (fav - target) * sign >= 0:
            fill = o[j] if (o[j] - target) * sign > 0 else target
            legs.append((rem, j, fill))
            return legs
        if be_at and (fav - (entry + sign * be_at * risk)) * sign >= 0:
            cur = max(cur, entry) if sign > 0 else min(cur, entry)
        best = max(best, c[j]) if sign > 0 else min(best, c[j])
        if trail and (part_done or not partial):
            t = best - sign * trail * atr
            cur = max(cur, t) if sign > 0 else min(cur, t)
        if hhmm[j] >= clock:
            legs.append((rem, j, c[j]))
            return legs
    legs.append((rem, len(o) - 1, c[-1]))
    return legs


# ---------------------------------------------------------------- options ---
def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_put(S, K, T, vol) -> float:
    if T <= 0 or vol <= 0:
        return max(K - S, 0.0)
    d1 = (math.log(S / K) + (RATE + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return K * math.exp(-RATE * T) * _ncdf(-d2) - S * _ncdf(-d1)


def weekly_expiry(ts: pd.Timestamp, weeks_ahead: int = 0) -> pd.Timestamp:
    wd = 3 if ts < pd.Timestamp("2025-09-01", tz=ts.tz) else 1
    d = ts.normalize()
    while d.weekday() != wd:
        d += pd.Timedelta(days=1)
    exp = d + pd.Timedelta(hours=15, minutes=30) + pd.Timedelta(days=7 * weeks_ahead)
    if exp <= ts:
        exp += pd.Timedelta(days=7)
    return exp


def _years(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return max((b - a).total_seconds(), 60.0) / (365 * 24 * 3600)


def _slip(p: float) -> float:
    return max(0.5, 0.005 * p)


def option_pnl(trade: dict, legs, ts_list, vol: float) -> dict[str, float]:
    """Rupee P&L per lot for several ways to express a SHORT (puts) or LONG (calls) view."""
    sign = 1.0 if trade["direction"] == "LONG" else -1.0
    S0, t0 = trade["entry"], ts_list[trade["i0"]]
    atm = round(S0 / 50) * 50
    width = max(50.0, round(trade["risk"] / 50) * 50)

    def price(S, K, T):
        # put for a short view; call for a long view via put-call parity
        p = bs_put(S, K, T, vol)
        return p if sign < 0 else p + S - K * math.exp(-RATE * T)

    structures = {
        "atm_weekly": [(+1, atm, 0)],
        "itm100_weekly": [(+1, atm - sign * 100, 0)],
        "atm_next_week": [(+1, atm, 1)],
        "debit_spread_weekly": [(+1, atm, 0), (-1, atm + sign * width, 0)],
        "debit_spread_next_week": [(+1, atm, 1), (-1, atm + sign * width, 1)],
    }
    out = {}
    for name, legs_def in structures.items():
        pnl_pts, cost_rs, premium = 0.0, 0.0, 0.0
        for qty, K, wk in legs_def:
            exp = weekly_expiry(t0, wk)
            p0 = price(S0, K, _years(t0, exp))
            premium += qty * p0
            for frac, j, S1 in legs:
                t1 = ts_list[j] + pd.Timedelta(minutes=5)
                p1 = price(S1, K, _years(t1, exp))
                pnl_pts += frac * qty * (p1 - p0) - frac * (_slip(p0) + _slip(p1))
            cost_rs += 60.0
        out[name] = pnl_pts * LOT - cost_rs
        out[name + "_premium"] = premium
    return out


# ---------------------------------------------------------------- replay ----
def replay(sessions, events, fam, ex, stop_mult, cost_pts, vix_by_date=None):
    f = FAMILIES[fam]
    ev = events[(events.strategy == "FB") & (events.w == f["w"]) & (events.direction == f["direction"])
                & (events.level_type.isin(KEY_LEVELS)) & (events.entry_hhmm < f["before"])]
    trades = []
    for date, g in ev.groupby("date", sort=True):
        s = sessions.get(date)
        if s is None:
            continue
        o, h, l, c, hhmm, ts_list = s
        busy, n = -1, 0
        for e in g.itertuples(index=False):
            if e.k <= busy or n >= 2:
                continue
            sign = 1.0 if e.direction == "LONG" else -1.0
            i0 = e.k + 1
            entry = o[i0]
            base = (entry - e.stop) * sign
            if base <= 1.0 or (entry - e.level_price) * sign <= 0:
                continue
            risk = base * stop_mult
            stop = entry - sign * risk
            atr = e.atr if np.isfinite(e.atr) else risk
            legs = simulate(o, h, l, c, hhmm, i0, sign, entry, stop, atr, ex)
            r = sum(fr * (px - entry) * sign / risk for fr, _, px in legs)
            t = {"date": date, "year": date[:4], "direction": e.direction, "level": e.level_type,
                 "entry_time": hhmm[i0], "i0": i0, "entry": entry, "risk": risk,
                 "r": r, "r_net": r - cost_pts / risk, "exit_idx": legs[-1][1]}
            if vix_by_date is not None and date in vix_by_date and np.isfinite(vix_by_date[date]):
                t.update(option_pnl(t, legs, ts_list, vix_by_date[date] / 100))
            trades.append(t)
            busy, n = legs[-1][1], n + 1
    return pd.DataFrame(trades)


def summarize(t: pd.DataFrame, n_days: int) -> dict:
    if t.empty:
        return {"trades": 0}
    loss = -t.r_net[t.r_net < 0].sum()
    eq = t.r_net.cumsum()
    out = {"trades": len(t), "trades_per_month": round(len(t) / n_days * 21, 1),
           "win_rate_pct": round(100 * (t.r > 0).mean(), 1),
           "expectancy_after_cost_r": round(t.r_net.mean(), 3),
           "profit_factor_after_cost": round(t.r_net[t.r_net > 0].sum() / loss, 2) if loss > 0 else None,
           "max_drawdown_after_cost_r": round(float((eq - eq.cummax()).min()), 1)}
    return out


def option_summary(t: pd.DataFrame) -> dict:
    res = {}
    for name in ("atm_weekly", "itm100_weekly", "atm_next_week", "debit_spread_weekly", "debit_spread_next_week"):
        if name not in t:
            continue
        x = t[name].dropna()
        if x.empty:
            continue
        eq = x.cumsum()
        loss = -x[x < 0].sum()
        res[name] = {"trades": len(x), "win_rate_pct": round(100 * (x > 0).mean(), 1),
                     "avg_rs_per_lot": round(x.mean(), 0), "total_rs_per_lot": round(x.sum(), 0),
                     "profit_factor": round(x[x > 0].sum() / loss, 2) if loss > 0 else None,
                     "max_drawdown_rs": round(float((eq - eq.cummax()).min()), 0),
                     "avg_net_premium_pts": round(t[name + "_premium"].mean(), 1)}
    return res


def prepare(folder: Path, cfg, workers: int, cache: Path):
    candles, daily = load_history(folder)
    sessions_list = [g.reset_index(drop=True) for _, g in candles.groupby(candles.timestamp.dt.date)]
    sessions_list = [s for s in sessions_list if len(s) >= 60]
    if cache.exists():
        events = pd.read_csv(cache)
    else:
        jobs = [(s, sessions_list[k - 1].tail(WARMUP_BARS) if k else s.iloc[:0], daily, cfg, False)
                for k, s in enumerate(sessions_list)]
        with ProcessPoolExecutor(workers) as pool:
            events = pd.DataFrame([e for ev in pool.map(day_events, jobs, chunksize=4) for e in ev])
        events.to_csv(cache, index=False)
    events["date"] = events["date"].astype(str)
    sessions = {}
    for s in sessions_list:
        sessions[s.timestamp.iloc[0].date().isoformat()] = (
            s.open.to_numpy(float), s.high.to_numpy(float), s.low.to_numpy(float), s.close.to_numpy(float),
            s.timestamp.dt.strftime("%H:%M").tolist(), list(s.timestamp))
    vix_by_date = None
    vp = folder / "vix_daily.csv"
    if vp.exists():
        v = pd.read_csv(vp)
        v["date"] = pd.to_datetime(v.timestamp).dt.date.astype(str)
        v["prev"] = v.close.shift(1)
        vix_by_date = dict(zip(v.date, v.prev))
    return sessions, events, len(sessions_list), float(candles.close.median()), vix_by_date


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", type=Path, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", default="auto", help="'auto' = median close / 22500, or a number")
    ap.add_argument("--options", action="store_true", help="add the option P&L model (NIFTY only)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"periods": {}}
    for folder, name in zip(args.data, args.names):
        candles, _ = load_history(folder)
        scale = float(candles.close.median()) / 22500 if args.scale == "auto" else float(args.scale)
        cfg = replace(Settings(), breakout_buffer_points=2.0 * scale)
        sessions, events, n_days, median_close, vix = prepare(folder, cfg, args.workers,
                                                              args.out / f"events_fb_{name}.csv")
        cost = 2.0 * scale
        per = {"sessions": n_days, "scale": round(scale, 3), "median_close": round(median_close, 1), "results": {}}
        for fam in FAMILIES:
            for sm in STOP_MULTS:
                for xn, ex in EXITS.items():
                    t = replay(sessions, events, fam, ex, sm, cost, vix if args.options else None)
                    key = f"{fam}|stop×{sm}|{xn}"
                    res = summarize(t, n_days)
                    if not t.empty and fam in ("E1", "E2") and xn in ("T1", "T0.75", "P1_trail1.5"):
                        res["by_year"] = {y: summarize(g, max(1, round(n_days * len(g) / len(t))))["expectancy_after_cost_r"]
                                          for y, g in t.groupby("year")}
                    if args.options and not t.empty and fam in ("E1", "E2"):
                        res["options"] = option_summary(t)
                    per["results"][key] = res
                    if fam == "E1" and sm == 2.5 and xn == "T1":
                        t.to_csv(args.out / f"trades_{name}_E1_T1.csv", index=False)
        report["periods"][name] = per
        print(f"{name}: done ({n_days} sessions, scale {scale:.2f})", flush=True)

    # Compact view: each scenario across periods
    keys = list(next(iter(report["periods"].values()))["results"].keys())
    table = []
    for k in keys:
        row = {"scenario": k}
        for name in args.names:
            r = report["periods"][name]["results"].get(k, {})
            row[name] = [r.get("trades_per_month"), r.get("win_rate_pct"), r.get("expectancy_after_cost_r")]
        table.append(row)
    report["table_[trades_per_month, win_pct, exp_after_cost_r]"] = table
    (args.out / "summary.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
