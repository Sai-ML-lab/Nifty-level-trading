# Free paper trading on GitHub Actions

Runs the paper-only failed-breakout strategy every trading day at no cost. Nothing to
host, no card to register, and no daily login.

## Why this option

| Option | Cost | Daily login? | Timing | Trade log | Verdict |
|---|---|---|---|---|---|
| **GitHub Actions (this repo is public)** | Free: standard runners cost nothing on public repos | No: Upstox Analytics Token lasts 1 year | 15-minute best-effort retries; manual fallback available | Kept between runs in the Actions cache; ledger CSVs pushed to a `paper-ledger` branch | **Chosen** |
| Oracle Cloud Always Free VM (Mumbai) | Free, card needed to sign up | No | Exact (systemd timer) | On the VM's disk | Best fallback if Actions timing ever disappoints; more setup and admin |
| Your Mac (launchd) | Free | No | Exact, but only while the Mac is awake | Local | Fine if the laptop is always on 09:10–15:35 |
| Render / Fly.io / Railway free tiers | Free tiers sleep, have no persistent disk, or no longer exist | — | — | Lost on restart | Not suitable |

Market data uses Upstox's **Analytics Token**: free, read-only, valid for one year, and per
Upstox's docs usable "from any server" without a static IP for market quotes, historical
candles and option chains. It cannot place orders, which suits a paper-only runner. Paper
fills are simulated inside the app from live bid/ask quotes.

## One-time setup (about 5 minutes)

1. **Merge the pull request into `main`.** GitHub only runs scheduled workflows from the default branch.
2. **Create an Analytics Token** in the Upstox developer console (Developer Apps → Analytics Token → Generate). Generating a new one revokes the old one.
3. **Add it as a secret:** repository Settings → Secrets and variables → Actions → New repository secret, named `UPSTOX_ANALYTICS_TOKEN`.
4. **Test it (optional):** Actions tab → *paper-trade* → Run workflow. Outside market hours it exits after writing an empty ledger; during market hours it trades until the stop time you enter (or the automatic one).

Do **not** add `UPSTOX_ACCESS_TOKEN`: the runner refuses to start if a trading token or any live flag is present.

## What runs, and when (IST)

The workflow now retries every 15 minutes from **07:37 through 16:22 IST** on weekdays.
GitHub's scheduler is still best effort and can delay or skip triggers; the shorter retry
interval improves the odds of getting a runner started early, but it is not a hard
availability guarantee. Only one run owns the SQLite database at a time. GitHub may keep
one pending run while another is active; newer pending runs can replace older pending ones.

| Run | Behaviour | Ends |
|---|---|---|
| First run that starts before 11:30 | Waits for 09:15, then polls market data | 12:00 and saves the database |
| Next queued run | Restores the database and continues polling | 15:32, after the 15:20 time exit |
| Any run that starts after 15:32 | Exports the ledger without market polling | Immediately |

If no run has started by 09:15, start one by hand: Actions → *paper-trade* → Run workflow.
The run log must show `PAPER_SESSION_START` before 09:30 and repeated timestamped
polls through the session. A successful green workflow that starts late is not evidence
of full-session coverage.

GitHub jobs are capped at 6 hours, hence the noon hand-over. One runner owns the database
at a time, and the failed-breakout exit rebuilds its state from candles, so an open position
carries over the hand-over safely. On a market holiday the run stops after ~20 failed polls.
For dependable, time-critical market coverage, use a dedicated scheduler/always-on runner
rather than relying solely on GitHub's best-effort cron.

Defaults in the workflow: failed-breakout on, the older breakout/retest entries off,
100-point in-the-money put. Change them without editing code under Settings → Secrets and
variables → Actions → **Variables**: `FB_ENABLED`, `FB_PUT_ITM_POINTS` (0 = ATM),
`IMMEDIATE_ENTRY_ENABLED`, `RETEST_ENTRY_ENABLED`.

## Where to see results

- **`paper-ledger` branch:** `README.md` (win rate, net P&L, today's trades), `paper_trades.csv`, `signals.csv`, `events/<date>.csv`. Updated after every run.
- **Each run's summary page** in the Actions tab shows the same table.
- **The full SQLite database** is attached to each run as an artifact for 7 days. Download it, set `TRADER_DB_PATH` to it and run `streamlit run streamlit_app.py` locally to browse it in the dashboard.

## Things to know

- **The repo is public**, so run logs and the ledger branch are visible to anyone. They hold prices and paper trades only, never the token (GitHub masks secrets in logs).
- **Late starts:** GitHub may delay or skip scheduled runs even with 15-minute retries. Check that the first session begins before 09:30 IST; manually dispatch it when needed. For dependable, time-critical market coverage, use an always-on runner or an external scheduler.
- **60-day rule:** GitHub pauses scheduled workflows in public repos after 60 days without repository activity. If that happens, re-enable *paper-trade* in the Actions tab.
- **Token expiry:** generate a new Analytics Token and update the secret once a year.
- **Paper results are approximate:** fills use the live ask/bid plus slippage, and charges are estimates.
