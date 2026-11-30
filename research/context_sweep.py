"""Market-context filters on top of the failed-breakout family that survived the sweep.

    python research/context_sweep.py --periods data/history data/holdout2022 data/holdout2026 \
        --names is_2023_2025 oos_2022 oos_2026 --events-dir results/sweep --out results/context

Reuses the candidate events cached by sweep.py (events_<name>.csv). Each event gets
context features known at entry time (nothing from later in the day):
  gap_pct          today's open vs the previous close, %
  prev_ret_pct     previous day's close vs its open, %
  prev_range_pct   previous day's high-low range, % of its close
  or_width_pct     opening range (09:15-09:30) width, % of open (only once it is complete)
  trend_atr        (close at the signal bar - today's open) / ATR
  vix              previous day's India VIX close (needs <period>/vix_daily.csv)
  vix_chg_pct      previous day's VIX change, %
  weekday, expiry  weekly expiry day (Thursday before 2025-09-01, Tuesday after; holidays ignored)
Filter thresholds are terciles/medians of the in-sample (first period) events only.
Results are spot points and R after a cost in points, not option P&L.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest_ideas import load_history  # noqa: E402
from nifty_trader.config import Settings  # noqa: E402
from sweep import metrics, replay, run_period  # noqa: E402

FAMILIES = {
    "FB2_key_<1130": {"strategy": ("FB", 2), "levels": "key", "time": "before_1130"},
    "FB3_key_<1030": {"strategy": ("FB", 3), "levels": "key", "time": "before_1030"},
    "FB2_all_<1130": {"strategy": ("FB", 2), "levels": "all", "time": "before_1130"},
    "FB3_key_<1130": {"strategy": ("FB", 3), "levels": "key", "time": "before_1130"},
}
DIRECTIONS = ["SHORT", "LONG"]
EXITS = {
    "tgt0.5_stop2": {"kind": "fixed", "target": 0.5, "stop_mult": 2.0},
    "tgt0.75_stop2": {"kind": "fixed", "target": 0.75, "stop_mult": 2.0},
    "tgt1_stop2": {"kind": "fixed", "target": 1.0, "stop_mult": 2.0},
    "tgt1.5_stop2": {"kind": "fixed", "target": 1.5, "stop_mult": 2.0},
    "tgt1_stop2.5": {"kind": "fixed", "target": 1.0, "stop_mult": 2.5},
    "managed_p1_trail2_stop2": {"kind": "managed", "partial_r": 1.0, "trail_atr": 2.0, "time_stop": 12, "stop_mult": 2.0},
}
NUMERIC = ["gap_pct", "prev_ret_pct", "prev_range_pct", "or_width_pct", "trend_atr", "vix", "vix_chg_pct"]


def add_features(events: pd.DataFrame, folder: Path) -> pd.DataFrame:
    candles, daily = load_history(folder)
    daily = daily.copy()
    daily["date"] = daily.timestamp.dt.date.astype(str)
    daily["prev_close"] = daily.close.shift(1)
    daily["prev_ret_pct"] = (daily.close / daily.open - 1).shift(1) * 100
    daily["prev_range_pct"] = ((daily.high - daily.low) / daily.close).shift(1) * 100
    vix_path = folder / "vix_daily.csv"
    if vix_path.exists():
        vix = pd.read_csv(vix_path)
        vix["date"] = pd.to_datetime(vix.timestamp).dt.date.astype(str)
        vix["vix"] = vix.close.shift(1)
        vix["vix_chg_pct"] = (vix.close.pct_change() * 100).shift(1)
        daily = daily.merge(vix[["date", "vix", "vix_chg_pct"]], on="date", how="left")
    else:
        daily["vix"] = np.nan
        daily["vix_chg_pct"] = np.nan
    candles["date"] = candles.timestamp.dt.date.astype(str)
    first = candles.groupby("date").first()
    orw = candles[candles.timestamp.dt.strftime("%H:%M").isin(["09:15", "09:20", "09:25"])].groupby("date")
    or_width = ((orw.high.max() - orw.low.min()) / orw.open.first() * 100).rename("or_width_pct")
    day_open = first.open.rename("day_open")
    ev = events.merge(daily[["date", "prev_close", "prev_ret_pct", "prev_range_pct", "vix", "vix_chg_pct"]],
                      on="date", how="left")
    ev = ev.merge(day_open, left_on="date", right_index=True, how="left")
    ev = ev.merge(or_width, left_on="date", right_index=True, how="left")
    ev["gap_pct"] = (ev.day_open / ev.prev_close - 1) * 100
    ev.loc[ev.entry_hhmm < "09:35", "or_width_pct"] = np.nan  # not complete yet
    # close of the signal bar
    closes = candles.set_index(["date", candles.groupby("date").cumcount()]).close
    ev["sig_close"] = [closes.get((d, k), np.nan) for d, k in zip(ev.date, ev.k)]
    ev["trend_atr"] = (ev.sig_close - ev.day_open) / ev.atr
    wd = pd.to_datetime(ev.date).dt.weekday
    ev["weekday"] = wd
    ev["expiry"] = np.where(pd.to_datetime(ev.date) < pd.Timestamp("2025-09-01"), wd == 3, wd == 1)
    return ev


def build_filters(is_events: pd.DataFrame) -> dict[str, tuple]:
    filters: dict[str, tuple] = {"none": ("none",)}
    for f in NUMERIC:
        s = is_events[f].dropna()
        if len(s) < 30:
            continue
        q1, q2, med = s.quantile(1 / 3), s.quantile(2 / 3), s.median()
        filters[f"{f}<{q1:.2f}"] = ("range", f, -np.inf, q1)
        filters[f"{f} {q1:.2f}..{q2:.2f}"] = ("range", f, q1, q2)
        filters[f"{f}>{q2:.2f}"] = ("range", f, q2, np.inf)
        filters[f"{f}<{med:.2f}"] = ("range", f, -np.inf, med)
        filters[f"{f}>{med:.2f}"] = ("range", f, med, np.inf)
    for d, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        filters[f"not_{name}"] = ("neq", "weekday", d)
    filters["expiry_day"] = ("eq", "expiry", True)
    filters["not_expiry_day"] = ("eq", "expiry", False)
    filters["gap_up"] = ("range", "gap_pct", 0.0, np.inf)
    filters["gap_down"] = ("range", "gap_pct", -np.inf, 0.0)
    filters["trend_up_so_far"] = ("range", "trend_atr", 0.0, np.inf)
    filters["trend_down_so_far"] = ("range", "trend_atr", -np.inf, 0.0)
    return filters


def apply_filter(ev: pd.DataFrame, spec: tuple) -> pd.DataFrame:
    kind = spec[0]
    if kind == "none":
        return ev
    if kind == "range":
        _, f, lo, hi = spec
        return ev[(ev[f] >= lo) & (ev[f] < hi)]
    if kind == "neq":
        return ev[ev[spec[1]] != spec[2]]
    return ev[ev[spec[1]] == spec[2]]


_G: dict = {}


def _init(data):
    _G.update(data)


def _job(args):
    period, fam, direction, exit_name, filt_name = args
    d = _G[period]
    entry = dict(FAMILIES[fam], direction=direction)
    ev = apply_filter(d["events"], _G["filters"][filt_name])
    t = replay(d["days"], ev, entry, EXITS[exit_name], _G["cfg"], _G["cost"])
    return (fam, direction, exit_name, filt_name), period, metrics(t, d["n_days"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="+", type=Path, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--events-dir", type=Path, default=Path("results/sweep"))
    ap.add_argument("--out", type=Path, default=Path("results/context"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cost-points", type=float, default=2.0)
    ap.add_argument("--min-trades-per-month", type=float, default=2.0)
    args = ap.parse_args()
    cfg = Settings()
    args.out.mkdir(parents=True, exist_ok=True)
    data = {}
    for folder, name in zip(args.periods, args.names):
        days, events, n_days = run_period(folder, cfg, args.workers, args.events_dir / f"events_{name}.csv")
        events = add_features(events, folder)
        data[name] = {"days": days, "events": events, "n_days": n_days}
        print(f"{name}: {len(events)} events, VIX coverage {events.vix.notna().mean():.0%}", flush=True)
    ins = args.names[0]
    fam_ev = data[ins]["events"]
    fam_ev = fam_ev[(fam_ev.strategy == "FB")]
    filters = build_filters(fam_ev)
    jobs = [(p, f, dr, x, fl) for p in args.names for f in FAMILIES for dr in DIRECTIONS
            for x in EXITS for fl in filters]
    print(f"{len(jobs) // len(args.names)} scenarios x {len(args.names)} periods", flush=True)
    shared = dict(data, filters=filters, cfg=cfg, cost=args.cost_points)
    table: dict = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(shared,)) as pool:
        for key, period, m in pool.map(_job, jobs, chunksize=8):
            table.setdefault(key, {})[period] = m
    rows = []
    for (fam, dr, ex, fl), per in table.items():
        row = {"family": fam, "direction": dr, "exit": ex, "filter": fl}
        for n in args.names:
            for k, v in per.get(n, {}).items():
                row[f"{n}.{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    exp_cols = [f"{n}.expectancy_after_cost_r" for n in args.names]
    tpm_cols = [f"{n}.trades_per_month" for n in args.names]
    df["worst_period_exp_after_cost"] = df[exp_cols].min(axis=1)
    df["min_trades_per_month"] = df[tpm_cols].min(axis=1)
    df["min_win_rate"] = df[[f"{n}.win_rate_pct" for n in args.names]].min(axis=1)
    df.to_csv(args.out / "context_all.csv", index=False)
    ok = df[df.min_trades_per_month >= args.min_trades_per_month]
    robust = ok[ok.worst_period_exp_after_cost > 0]
    show = ["family", "direction", "exit", "filter", "min_win_rate", "worst_period_exp_after_cost", "min_trades_per_month"] + \
        [f"{n}.{m}" for n in args.names for m in ("trades_per_month", "win_rate_pct", "expectancy_after_cost_r", "max_drawdown_after_cost_r")]
    base = ok[ok["filter"] == "none"]
    report = {
        "scenarios": len(df), "with_enough_trades": len(ok), "positive_after_cost_every_period": len(robust),
        "filters": {k: [str(x) for x in v] for k, v in filters.items()},
        "unfiltered_baselines": base.sort_values("worst_period_exp_after_cost", ascending=False)[show].head(16).to_dict("records"),
        "top30_by_worst_period_profit": robust.sort_values("worst_period_exp_after_cost", ascending=False)[show].head(30).to_dict("records"),
        "top20_by_min_win_rate_among_robust": robust.sort_values("min_win_rate", ascending=False)[show].head(20).to_dict("records"),
        "robust_count_by_filter": robust["filter"].value_counts().head(25).to_dict(),
        "robust_count_by_direction": robust["direction"].value_counts().to_dict(),
    }
    (args.out / "context_summary.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {args.out / 'context_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
