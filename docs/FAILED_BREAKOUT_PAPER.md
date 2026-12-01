# Morning failed-breakout short (paper only)

Off by default. Turn on with `FB_ENABLED=1` in `.env`. Signals from this strategy are
**paper only**: the live staging path and the dashboard's live tab reject them, whatever
the live-trading flags say.

## Rule

Frozen from the research in `research/frozen_rule.py` (family E1, exit `P1_trail2`, stop 2.5x).
Nothing here was re-tuned for the app.

| Step | What happens |
|---|---|
| Breakout | A completed 5-minute candle closes more than `BREAKOUT_BUFFER_POINTS` above ORH, PDH or PDC, after the previous close was at or below it |
| Failure | Within `FB_WINDOW_BARS` (3) candles, a candle closes more than the buffer back below that level |
| Time | The entry (the bar after the failure) must start before `FB_LAST_ENTRY_TIME` (10:30 IST) |
| Stop | Base risk = highest high since the breakout + buffer − entry (must be > 1 point). Stop = entry + `FB_STOP_MULTIPLIER` (2.5) × base risk |
| Exit | Sell half at `FB_PARTIAL_R` (1R), move the stop to breakeven, then trail the rest `FB_TRAIL_ATR` (2) × ATR(14) above the lowest close. Flat by 15:20 |
| Instrument | Front weekly put at the listed strike nearest spot + `FB_PUT_ITM_POINTS` (100 = 100 points in the money; 0 = ATM), passing the usual premium, spread, volume and OI filters |

Breakouts are tracked by replaying the whole session on every poll, with levels as they
stood at each candle, so a restart mid-morning does not lose a pending breakout. ATR(14) is
warmed up on the previous session's last 5-minute bars (fetched once a day); if that fetch
fails the trail falls back to one risk unit.

## Sizing and risk

- Lots = min(`FB_MAX_LOTS`, budget ÷ modelled stop loss per lot, `FB_MAX_POSITION_VALUE_INR` ÷ premium per lot).
- Modelled stop loss per lot = spot stop distance × |delta| (at least 0.5) × lot size + estimated charges, against `FB_RISK_PER_TRADE_INR`.
- Two lots are the default so the half-off step is possible. With one lot there is no partial: at 1R the whole position moves to breakeven and trails.
- The premium stop is only a catastrophic backstop (`FB_PREMIUM_BACKSTOP_PCT`, 60% below the fill); the spot stop and trail manage the trade.
- The shared daily gates still apply: kill switch, `MAX_TRADES_PER_DAY`, `MAX_DAILY_LOSS_INR`, one open position at a time.
- When both strategies fire on the same candle, the failed-breakout signal is processed first.

## How it differs from the backtest

- The backtest entered at the next bar's open; the app fills at the live ask (+ slippage) when the poll sees the failure candle, and exits at the live bid (− slippage).
- Stop, partial and trail are checked on completed 5-minute bars that started after the fill, so the bar in progress at entry is ignored (as the existing strategy does).
- Option P&L in the research was a Black-Scholes estimate from India VIX. Paper results will show real quotes, spreads and IV, which is the point of paper trading it.

## What the research found

On NIFTY, after costs: about +0.10R per trade in 2023–25, +0.12R in 2022 and +0.17R in 2026.
The edge was flat in 2024–25 and the
same rule made nothing on BANKNIFTY or FINNIFTY, so treat it as unproven until paper results
agree.
