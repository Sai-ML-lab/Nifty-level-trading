"""Broad scenario sweep: entries x filters x exits, ranked by win rate with costs shown.

    python research/sweep.py --periods data/history data/holdout2022 data/holdout2026 \
        --names is_2023_2025 oos_2022 oos_2026 --out results/sweep --workers 8

Step 1 (slow, once per period): find every candidate entry event per session.
  * BO  - the app's own READY signal (all filters on), entry at the next open.
  * FBw - failed breakout: breakout closes back through the level within w bars
          (w = 1, 2, 3); enter the opposite way at the next open.
Step 2 (fast): replay those events through every filter/exit combination with the
same session rules (one position at a time, max 2 trades/day, flat by 15:20).

Approximation vs the single-variant scripts: events are detected independently of
whether a position was open, then skipped while one is. Results are spot points and R.
"Win" means the trade's R is above 0; "win after cost" subtracts the cost first.
The first period passed is the in-sample one used for ranking.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest_ideas import WARMUP_BARS, _could_trigger, fast_levels, load_history  # noqa: E402
from nifty_trader.config import Settings  # noqa: E402
from nifty_trader.levels import next_target  # noqa: E402
from nifty_trader.strategy import evaluate_signals  # noqa: E402

KEY_LEVELS = {"ORH", "ORL", "PDH", "PDL", "PDC"}


def _atr(frame: pd.DataFrame) -> np.ndarray:
    prev = frame.close.shift(1)
    tr = pd.concat([frame.high - frame.low, (frame.high - prev).abs(), (frame.low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=14).mean().to_numpy()


def _ltype(name: str) -> str:
    return re.sub(r"_\d+$", "", str(name))


def day_events(args) -> list[dict]:
    """All candidate entries in one session (both strategies)."""
    day, prior_tail, daily, cfg = args[:4]
    include_bo = args[4] if len(args) > 4 else True
    buf = float(cfg.breakout_buffer_points)
    last_entry = time.fromisoformat(cfg.last_entry_time)
    session_day = pd.Timestamp(day.timestamp.iloc[0]).date()
    prior = daily[daily.timestamp.dt.date < session_day]
    prior_daily = prior.iloc[-1] if not prior.empty else None
    atr = _atr(pd.concat([prior_tail, day], ignore_index=True))[len(prior_tail):]
    hhmm = day.timestamp.dt.strftime("%H:%M").tolist()
    closes, highs, lows, opens = (day[c].to_numpy(float) for c in ("close", "high", "low", "open"))
    events: list[dict] = []
    pending: dict[int, list[dict]] = {1: [], 2: [], 3: []}
    for k in range(1, len(day) - 1):
        if (pd.Timestamp(day.timestamp.iloc[k]) + pd.Timedelta(minutes=5)).time() > last_entry:
            break
        today = day.iloc[: k + 1]
        levels = fast_levels(today, prior_daily, cfg)
        a = float(atr[k]) if np.isfinite(atr[k]) else np.nan
        # --- BO: the app's own signal --------------------------------------
        if include_bo and k + 1 >= 20 and _could_trigger(today, levels, cfg):
            sigs, _, _ = evaluate_signals(today, levels, cfg)
            if sigs:
                s = sigs[0]
                events.append({"k": k, "strategy": "BO", "w": 0, "direction": s["direction"],
                               "level": s["level_name"], "level_price": s["level_price"],
                               "stop": s["spot_stop"], "level_target": s["spot_target"], "atr": a})
        # --- FB: failed breakouts for each window -----------------------------
        c, pc = closes[k], closes[k - 1]
        for w, plist in pending.items():
            keep, fired = [], None
            for b in plist:
                if b["up"]:
                    b["ext"] = max(b["ext"], highs[k]); failed = c < b["L"] - buf
                else:
                    b["ext"] = min(b["ext"], lows[k]); failed = c > b["L"] + buf
                if failed and fired is None:
                    fired = b
                elif not failed and k - b["j"] < w:
                    keep.append(b)
            pending[w] = keep
            if fired is not None:
                direction = "SHORT" if fired["up"] else "LONG"
                stop = fired["ext"] + buf if fired["up"] else fired["ext"] - buf
                tgt = next_target(levels, opens[k + 1], direction, 0.0)
                events.append({"k": k, "strategy": "FB", "w": w, "direction": direction,
                               "level": fired["name"], "level_price": fired["L"], "stop": stop,
                               "level_target": tgt, "atr": a})
        for lv in levels.itertuples(index=False):
            L, side = float(lv.price), str(lv.side)
            up = side in {"RESISTANCE", "REFERENCE"} and pc <= L + buf < c
            dn = side in {"SUPPORT", "REFERENCE"} and pc >= L - buf > c
            if up or dn:
                for plist in pending.values():
                    if not any(abs(b["L"] - L) < 1e-9 for b in plist):
                        plist.append({"up": up, "L": L, "name": lv.name, "j": k,
                                      "ext": highs[k] if up else lows[k]})
    for e in events:
        e["date"] = session_day.isoformat()
        e["entry_hhmm"] = hhmm[e["k"] + 1]
        e["level_type"] = _ltype(e["level"])
    return events


def _exit(o, h, l, c, te, i0, sign, entry, stop, target, atr, ex) -> tuple[int, float]:
    """Numpy exit simulator. Returns (exit index, R)."""
    risk = (entry - stop) * sign
    managed = ex["kind"] == "managed"
    booked, rem, cur, best, partial = 0.0, 1.0, stop, entry, False
    for j in range(i0, len(o)):
        adverse = l[j] if sign > 0 else h[j]
        fav = h[j] if sign > 0 else l[j]
        if (adverse - cur) * sign <= 0:
            fill = o[j] if (o[j] - cur) * sign < 0 else cur
            return j, booked + rem * (fill - entry) * sign / risk
        if managed:
            if not partial and (fav - (entry + sign * ex["partial_r"] * risk)) * sign >= 0:
                booked, rem, partial, cur = 0.5 * ex["partial_r"], 0.5, True, entry
            best = max(best, c[j]) if sign > 0 else min(best, c[j])
            if partial:
                t = best - sign * ex["trail_atr"] * atr
                cur = max(cur, t) if sign > 0 else min(cur, t)
            if not partial and j - i0 + 1 >= ex["time_stop"] and (c[j] - entry) * sign / risk < 0.3:
                return j, (c[j] - entry) * sign / risk
        elif (fav - target) * sign >= 0:
            fill = o[j] if (o[j] - target) * sign > 0 else target
            return j, (fill - entry) * sign / risk
        if j >= te:
            return j, booked + rem * (c[j] - entry) * sign / risk
    return len(o) - 1, booked + rem * (c[-1] - entry) * sign / risk


ENTRY_GRID = {
    "strategy": [("BO", 0), ("FB", 1), ("FB", 2), ("FB", 3)],
    "levels": ["all", "key", "swing"],
    "time": ["all", "before_1030", "before_1130", "skip_1130_1330"],
    "direction": ["both", "LONG", "SHORT"],
}
EXIT_GRID = (
    [{"kind": "fixed", "target": t, "stop_mult": m} for t in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, "level")
     for m in (1.0, 1.5, 2.0)]
    + [{"kind": "managed", "partial_r": p, "trail_atr": tr, "time_stop": ts, "stop_mult": m}
       for p in (0.5, 1.0) for tr in (1.0, 2.0) for ts in (6, 12) for m in (1.0, 1.5)]
)


def _time_ok(hhmm: str, rule: str) -> bool:
    return {"all": True, "before_1030": hhmm < "10:30", "before_1130": hhmm < "11:30",
            "skip_1130_1330": not ("11:30" <= hhmm < "13:30")}[rule]


def replay(days: dict, events: pd.DataFrame, entry: dict, ex: dict, cfg, cost: float) -> pd.DataFrame:
    strat, w = entry["strategy"]
    ev = events[(events.strategy == strat) & (events.w == w)]
    if entry["levels"] == "key":
        ev = ev[ev.level_type.isin(KEY_LEVELS)]
    elif entry["levels"] == "swing":
        ev = ev[~ev.level_type.isin(KEY_LEVELS)]
    if entry["direction"] != "both":
        ev = ev[ev.direction == entry["direction"]]
    ev = ev[np.array([_time_ok(t, entry["time"]) for t in ev.entry_hhmm], dtype=bool)]
    rows, buf = [], float(cfg.breakout_buffer_points)
    for date, g in ev.groupby("date", sort=True):
        o, h, l, c, te = days[date]
        busy_until, n = -1, 0
        for e in g.itertuples(index=False):
            if e.k <= busy_until or n >= cfg.max_trades_per_day:
                continue
            sign = 1.0 if e.direction == "LONG" else -1.0
            i0 = e.k + 1
            entry_px = o[i0]
            base_risk = (entry_px - e.stop) * sign
            if base_risk <= 1.0 or (entry_px - e.level_price) * sign <= (buf if strat == "BO" else 0):
                continue
            risk = base_risk * ex["stop_mult"]
            stop = entry_px - sign * risk
            if ex["kind"] == "fixed":
                if ex["target"] == "level":
                    if e.level_target is None or not np.isfinite(e.level_target):
                        continue
                    target = float(e.level_target)
                    if (target - entry_px) * sign <= 0:
                        continue
                else:
                    target = entry_px + sign * float(ex["target"]) * risk
            else:
                target = None
            a = e.atr if np.isfinite(e.atr) else risk
            j, r = _exit(o, h, l, c, te, i0, sign, entry_px, stop, target, a, ex)
            rows.append((date, r, r - cost / risk, risk))
            busy_until, n = j, n + 1
    return pd.DataFrame(rows, columns=["date", "r", "r_net", "risk"])


def metrics(t: pd.DataFrame, n_days: int) -> dict:
    if t.empty:
        return {"trades": 0}
    loss = -t.r_net[t.r_net < 0].sum()
    eq = t.r_net.cumsum()
    return {"trades": len(t), "trades_per_month": round(len(t) / n_days * 21, 1),
            "win_rate_pct": round(100 * (t.r > 0).mean(), 1),
            "win_rate_after_cost_pct": round(100 * (t.r_net > 0).mean(), 1),
            "expectancy_r": round(t.r.mean(), 3), "expectancy_after_cost_r": round(t.r_net.mean(), 3),
            "profit_factor_after_cost": round(t.r_net[t.r_net > 0].sum() / loss, 2) if loss > 0 else None,
            "max_drawdown_after_cost_r": round(float((eq - eq.cummax()).min()), 1)}


_G: dict = {}


def _init(days, events, cfg, cost, n_days):
    _G.update(days=days, events=events, cfg=cfg, cost=cost, n_days=n_days)


def _scenario_job(args):
    entry, ex, key = args
    t = replay(_G["days"], _G["events"], entry, ex, _G["cfg"], _G["cost"])
    return key, metrics(t, _G["n_days"])


def run_period(folder: Path, cfg, workers: int, cache: Path) -> tuple[dict, pd.DataFrame, int]:
    candles, daily = load_history(folder)
    sessions = [g.reset_index(drop=True) for _, g in candles.groupby(candles.timestamp.dt.date)]
    sessions = [s for s in sessions if len(s) >= 60]
    if cache.exists():
        events = pd.read_csv(cache)
    else:
        jobs = [(s, sessions[k - 1].tail(WARMUP_BARS) if k else s.iloc[:0], daily, cfg)
                for k, s in enumerate(sessions)]
        with ProcessPoolExecutor(workers) as pool:
            events = pd.DataFrame([e for ev in pool.map(day_events, jobs, chunksize=4) for e in ev])
        events.to_csv(cache, index=False)
    days = {}
    for s in sessions:
        end = (s.timestamp + pd.Timedelta(minutes=5)).dt.time
        te_idx = np.flatnonzero(end.to_numpy() >= time(15, 20))
        days[s.timestamp.iloc[0].date().isoformat()] = (
            s.open.to_numpy(float), s.high.to_numpy(float), s.low.to_numpy(float),
            s.close.to_numpy(float), int(te_idx[0]) if len(te_idx) else len(s) - 1)
    events["date"] = events["date"].astype(str)
    return days, events, len(sessions)


def scenario_key(entry: dict, ex: dict) -> str:
    strat, w = entry["strategy"]
    e = f"{strat}{w or ''}|lv={entry['levels']}|t={entry['time']}|dir={entry['direction']}"
    if ex["kind"] == "fixed":
        x = f"fixed tgt={ex['target']} stop×{ex['stop_mult']}"
    else:
        x = f"managed p={ex['partial_r']}R trail={ex['trail_atr']}ATR ts={ex['time_stop']} stop×{ex['stop_mult']}"
    return f"{e} || {x}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", type=Path, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/sweep"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cost-points", type=float, default=2.0)
    ap.add_argument("--min-trades-per-month", type=float, default=4.0)
    args = ap.parse_args()
    cfg = Settings()
    args.out.mkdir(parents=True, exist_ok=True)
    scenarios = []
    for vals in itertools.product(*ENTRY_GRID.values()):
        entry = dict(zip(ENTRY_GRID.keys(), vals))
        for ex in EXIT_GRID:
            scenarios.append((entry, ex))
    print(f"{len(scenarios)} scenarios x {len(args.periods)} periods", flush=True)

    table: dict[str, dict] = {}
    for folder, name in zip(args.periods, args.names):
        days, events, n_days = run_period(folder, cfg, args.workers, args.out / f"events_{name}.csv")
        print(f"{name}: {n_days} sessions, {len(events)} candidate events", flush=True)
        jobs = [(e, x, scenario_key(e, x)) for e, x in scenarios]
        with ProcessPoolExecutor(args.workers, initializer=_init,
                                 initargs=(days, events, cfg, args.cost_points, n_days)) as pool:
            for key, m in pool.map(_scenario_job, jobs, chunksize=16):
                table.setdefault(key, {})[name] = m
        print(f"{name}: done", flush=True)

    rows = []
    for key, per in table.items():
        row = {"scenario": key}
        for name in args.names:
            for k, v in (per.get(name) or {}).items():
                row[f"{name}.{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "sweep_all.csv", index=False)

    ins = args.names[0]
    eligible = df[df[f"{ins}.trades_per_month"].fillna(0) >= args.min_trades_per_month]
    cols = ["scenario"] + [f"{n}.{m}" for n in args.names for m in
                           ("trades_per_month", "win_rate_pct", "expectancy_after_cost_r", "profit_factor_after_cost")]
    top_win = eligible.sort_values(f"{ins}.win_rate_pct", ascending=False).head(25)[cols]
    top_exp = eligible.sort_values(f"{ins}.expectancy_after_cost_r", ascending=False).head(25)[cols]
    oos = [n for n in args.names[1:]]
    robust = eligible.copy()
    for n in args.names:
        robust = robust[robust[f"{n}.expectancy_after_cost_r"].fillna(-9) > 0]
    robust = robust.sort_values(f"{ins}.win_rate_pct", ascending=False)[cols]
    hi = eligible[eligible[f"{ins}.win_rate_pct"] >= 60]
    report = {
        "scenarios": len(df), "eligible_in_sample": len(eligible), "cost_points": args.cost_points,
        "min_trades_per_month": args.min_trades_per_month,
        "share_of_60pct_win_scenarios_losing_after_cost_in_sample":
            round(float((hi[f"{ins}.expectancy_after_cost_r"] <= 0).mean()), 3) if len(hi) else None,
        "count_60pct_win_scenarios": int(len(hi)),
        "positive_after_cost_in_every_period": len(robust),
        "top25_by_in_sample_win_rate": top_win.to_dict("records"),
        "top25_by_in_sample_expectancy_after_cost": top_exp.to_dict("records"),
        "positive_after_cost_in_every_period_list": robust.head(25).to_dict("records"),
        "out_of_sample_periods": oos,
    }
    (args.out / "sweep_summary.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {args.out / 'sweep_summary.json'} and sweep_all.csv", flush=True)


if __name__ == "__main__":
    main()
