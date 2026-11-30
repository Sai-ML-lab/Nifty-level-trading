# Strategy research backtests

1. Download history (needs network access to api.upstox.com):
   `python research/fetch_upstox_history.py --start 2023-01-01 --end 2025-12-31 --out data/history`
   Or place your own `nifty_5m.csv` and `nifty_daily.csv` (columns: timestamp, open, high, low, close) in a folder.
2. Run every idea against the baseline:
   `python research/backtest_ideas.py --data data/history --out results/ideas --verify-levels 5`
3. Read `results/ideas/summary.json` (overall, first half and second half of the sample, exit reasons,
   and which entry gate filtered the most triggers) and the per-variant `trades_*.csv`.

Results are spot points and R multiples, not option P&L. New strategy flags
(`allow_prior_session_warmup`, `min_target_atr_multiple`) are off unless a variant sets them.
