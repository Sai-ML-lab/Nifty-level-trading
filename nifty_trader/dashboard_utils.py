from __future__ import annotations

import pandas as pd


def filter_trades_by_mode(trades: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Return a copy of trades belonging to the requested execution mode.

    Use explicit column indexing: DataFrame attribute access can resolve to
    built-in methods (for example, trades.mode resolves to DataFrame.mode).
    """
    if "mode" not in trades.columns:
        raise KeyError("Trade records are missing the required 'mode' column")
    return trades.loc[trades["mode"].eq(mode)].copy()
