"""Failed-breakout reversal backtest, plus a trade breakdown for any trades CSV.

    python research/failed_breakout.py --data data/history --out results/failed_breakout \
        --slice-baseline results/ideas/trades_baseline.csv

Setup (all decisions on completed 5-minute closes, entries at the next bar's open):
1. Breakout: previous close <= level + buffer and close > level + buffer at a
   RESISTANCE/REFERENCE level (mirror for a breakdown of SUPPORT/REFERENCE).
   No SMA/FVG/RSI filters: we want the breakouts that fail.
2. Failure: within ``window`` bars after the breakout bar, a bar closes back
   below level - buffer (mirror for breakdowns).
3. Entry: the opposite direction at the next bar's open, if that open is still on
   the failed side of the level and inside the stop.
4. Stop: the most extreme price reached since the breakout, plus the buffer.
5. Target: a fixed R multiple, or the next level beyond entry (min R:R), or managed
   exits (half at 1R, breakeven, ATR trail, time stop).
Same session limits as the baseline: one position at a time, max trades per day,
no entry after LAST_ENTRY_TIME, flat by 15:20.
Results are spot points and R, not option P&L.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest_ideas import WARMUP_BARS, _simulate_exit, fast_levels, load_history, summarize  # noqa: E402
from nifty_trader.config import Settings  # noqa: E402
from nifty_trader.levels import next_target  # noqa: E402

KEY_LEVELS = ("ORH", "ORL", "PDH", "PDL", "PDC")

VARIANTS = {
    "fb_w1_2R": {"window": 1, "target": "r", "r": 2.0, "exit": "fixed"},
    "fb_w2_2R": {"window": 2, "target": "r", "r": 2.0, "exit": "fixed"},
    "fb_w3_2R": {"window": 3, "target": "r", "r": 2.0, "exit": "fixed"},
    "fb_w2_1.5R": {"window": 2, "target": "r", "r": 1.5, "exit": "fixed"},
    "fb_w2_1R": {"window": 2, "target": "r", "r": 1.0, "exit": "fixed"},
    "fb_w2_level": {"window": 2, "target": "level", "min_rr": 1.2, "exit": "fixed"},
    "fb_w2_managed": {"window": 2, "target": "r", "r": 3.0, "exit": "managed"},
    # Rules chosen after the 2023-2025 slice analysis; validate only on unseen data.
    "fb_key_managed": {"window": 2, "target": "r", "r": 3.0, "exit": "managed",
                       "level_types": KEY_LEVELS},
    "fb_key_managed_skip_midday": {"window": 2, "target": "r", "r": 3.0, "exit": "managed",
                                   "level_types": KEY_LEVELS, "skip": ("11:30", "13:30")},
}


def _atr(frame: pd.DataFrame) -> pd.Series:
    prev = frame.close.shift(1)
    tr = pd.concat([frame.high - frame.low, (frame.high - prev).abs(), (frame.low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def run_fb_day(args) -> list[dict]:
    day, prior_tail, daily, cfg, p = args
    buf = float(cfg.breakout_buffer_points)
    last_entry = time.fromisoformat(cfg.last_entry_time)
    session_day = pd.Timestamp(day.timestamp.iloc[0]).date()
    prior = daily[daily.timestamp.dt.date < session_day]
    prior_daily = prior.iloc[-1] if not prior.empty else None
    full = pd.concat([prior_tail, day], ignore_index=True)
    atr = _atr(full).iloc[len(prior_tail):].reset_index(drop=True)

    trades: list[dict] = []
    pending: list[dict] = []  # breakouts waiting to fail
    traded_today = 0
    k = 1
    while k < len(day) - 1:
        bar, prev = day.iloc[k], day.iloc[k - 1]
        if (pd.Timestamp(bar.timestamp) + pd.Timedelta(minutes=5)).time() > last_entry:
            break
        c, pc = float(bar.close), float(prev.close)
        levels = fast_levels(day.iloc[: k + 1], prior_daily, cfg)

        # 1) does any pending breakout fail on this bar?
        signal = None
        still = []
        for b in pending:
            if b["up"]:
                b["extreme"] = max(b["extreme"], float(bar.high))
                failed = c < b["level"] - buf
            else:
                b["extreme"] = min(b["extreme"], float(bar.low))
                failed = c > b["level"] + buf
            if failed and signal is None:
                signal = b
            elif k - b["j"] < p["window"] and not failed:
                still.append(b)
        pending = still

        # 2) new breakouts on this bar (only once there is no failure to trade)
        if signal is None:
            for lv in levels.itertuples(index=False):
                L, side = float(lv.price), str(lv.side)
                if any(abs(b["level"] - L) < 1e-9 for b in pending):
                    continue
                if side in {"RESISTANCE", "REFERENCE"} and pc <= L + buf < c:
                    pending.append({"up": True, "level": L, "name": lv.name, "j": k, "extreme": float(bar.high)})
                elif side in {"SUPPORT", "REFERENCE"} and pc >= L - buf > c:
                    pending.append({"up": False, "level": L, "name": lv.name, "j": k, "extreme": float(bar.low)})
            k += 1
            continue

        if traded_today >= cfg.max_trades_per_day:
            k += 1
            continue
        allowed_types = p.get("level_types")
        level_type = re.sub(r"_\d+$", "", str(signal["name"]))
        entry_hhmm = pd.Timestamp(day.iloc[k + 1].timestamp).strftime("%H:%M")
        skip = p.get("skip")
        if (allowed_types and level_type not in allowed_types) or (skip and skip[0] <= entry_hhmm < skip[1]):
            pending = []
            k += 1
            continue
        direction = "SHORT" if signal["up"] else "LONG"
        sign = 1.0 if direction == "LONG" else -1.0
        entry_i = k + 1
        entry = float(day.iloc[entry_i].open)
        stop = signal["extreme"] + buf if direction == "SHORT" else signal["extreme"] - buf
        risk = (entry - stop) * sign
        on_failed_side = (entry - signal["level"]) * sign > 0
        a = float(atr.iloc[k]) if pd.notna(atr.iloc[k]) else risk
        if risk <= 1.0 or not on_failed_side:
            pending = []
            k += 1
            continue
        if p["target"] == "level":
            target = next_target(levels, entry, direction, 0.0)
            if target is None or abs(target - entry) / risk < p["min_rr"]:
                pending = []
                k += 1
                continue
        else:
            target = entry + sign * p["r"] * risk
        exit_cfg = {"kind": "managed"} if p["exit"] == "managed" else {"kind": "fixed"}
        exit_i, r, reason = _simulate_exit(day, entry_i, direction, entry, stop, target, a, exit_cfg)
        trades.append({
            "date": session_day.isoformat(),
            "entry_time": pd.Timestamp(day.iloc[entry_i].timestamp).strftime("%H:%M"),
            "direction": direction, "mode": "FAILED_BREAKOUT", "level": signal["name"],
            "entry": entry, "stop": stop, "target": target, "risk_points": risk,
            "bars_to_fail": k - signal["j"], "r": r, "points": r * risk, "exit_reason": reason,
        })
        traded_today += 1
        pending = []
        k = max(k + 1, exit_i + 1)
    return trades


def slice_trades(trades: pd.DataFrame, split: str) -> list[dict]:
    """Expectancy by level type, direction and time bucket, for each half of the sample."""
    if trades.empty:
        return []
    t = trades.copy()
    t["level_type"] = t.level.astype(str).map(lambda s: re.sub(r"_\d+$", "", s))
    hhmm = t.entry_time.astype(str)
    t["time_bucket"] = pd.cut(hhmm.str[:2].astype(int) * 60 + hhmm.str[3:5].astype(int),
                              [0, 630, 690, 750, 810, 900, 24 * 60],
                              labels=["<10:30", "10:30-11:30", "11:30-12:30", "12:30-13:30", "13:30-15:00", ">15:00"])
    t["half"] = (t.date >= split).map({False: "h1", True: "h2"})
    rows = []
    for col in ("level_type", "direction", "time_bucket", "mode"):
        for key, g in t.groupby(col, observed=True):
            row = {"slice": col, "value": str(key), "trades": len(g),
                   "win_rate_pct": round(100 * (g.r > 0).mean(), 1), "expectancy_r": round(g.r.mean(), 3)}
            for h, gh in g.groupby("half"):
                row[f"{h}_trades"] = len(gh)
                row[f"{h}_expectancy_r"] = round(gh.r.mean(), 3)
            row["positive_both_halves"] = bool(row.get("h1_expectancy_r", -1) > 0 and row.get("h2_expectancy_r", -1) > 0)
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/failed_breakout"))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--slice-baseline", type=Path, help="trades CSV from backtest_ideas.py to break down")
    ap.add_argument("--cost-points", type=float, default=2.0,
                    help="round-trip cost in spot points (option spread, slippage, charges via delta)")
    args = ap.parse_args()
    candles, daily = load_history(args.data)
    sessions = [g.reset_index(drop=True) for _, g in candles.groupby(candles.timestamp.dt.date)]
    sessions = [s for s in sessions if len(s) >= 60]
    split = sessions[len(sessions) // 2].timestamp.iloc[0].date().isoformat()
    half = len(sessions) // 2
    cfg = Settings()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"sessions": len(sessions), "split_date": split, "variants": {}, "slices": {}}

    if args.slice_baseline and args.slice_baseline.exists():
        base = pd.read_csv(args.slice_baseline)
        report["slices"]["baseline"] = slice_trades(base, split)

    for name in args.variants:
        p = VARIANTS[name]
        jobs = [(s, sessions[k - 1].tail(WARMUP_BARS) if k else s.iloc[:0], daily, cfg, p)
                for k, s in enumerate(sessions)]
        with ProcessPoolExecutor(args.workers) as pool:
            trades = pd.DataFrame([t for tr in pool.map(run_fb_day, jobs, chunksize=8) for t in tr])
        trades.to_csv(args.out / f"trades_{name}.csv", index=False)
        entry = {"all": summarize(trades, len(sessions))}
        if not trades.empty:
            net = trades.r - args.cost_points / trades.risk_points
            entry["all"]["expectancy_after_cost_r"] = round(float(net.mean()), 3)
            entry["all"]["cost_points"] = args.cost_points
            entry["first_half"] = summarize(trades[trades.date < split], half)
            entry["second_half"] = summarize(trades[trades.date >= split], len(sessions) - half)
            entry["by_exit_reason"] = trades.exit_reason.value_counts().to_dict()
            report["slices"][name] = slice_trades(trades, split)
        report["variants"][name] = entry
        print(name, json.dumps(entry["all"]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
