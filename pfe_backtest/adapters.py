"""Glue for plugging the team's model in.

If the model outputs a per-day PAIR SIGNAL rather than ticker weights, save it
as a CSV like this and call pair_signal_to_weights():

    date,spread_position,hedge_ratio,size
    2022-01-03,0,0.85,1.0
    2022-01-04,1,0.85,1.0      # 1 = long PFE / short partner
    2022-01-05,-1,0.86,0.7     # -1 = short PFE / long partner; 0 = flat

  spread_position  required. -1, 0, +1 (or any number in between for partial size)
  hedge_ratio      optional. beta in log(PFE) = a + beta*log(partner). Default: the value you pass.
  size             optional. gross exposure as a fraction of equity (e.g. from a vol model). Default 1.0

Each row must use only information available at that day's close.
The engine itself lags by one day, so do NOT shift it yourself.

If the model only produces a VOLATILITY forecast (e.g. GARCH), use
vol_forecast_to_size() to turn it into the `size` column above.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def read_signal_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime")), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col])
    return df.set_index(date_col).sort_index()


def pair_signal_to_weights(signal: pd.DataFrame, lead: str = "PFE", partner: str = "MRK",
                           default_hedge_ratio: float = 1.0) -> pd.DataFrame:
    if "spread_position" not in signal:
        raise ValueError("signal needs a 'spread_position' column")
    pos = signal["spread_position"].astype(float).fillna(0.0)
    beta = signal["hedge_ratio"].astype(float).ffill().fillna(default_hedge_ratio) \
        if "hedge_ratio" in signal else pd.Series(default_hedge_ratio, index=signal.index)
    size = signal["size"].astype(float).fillna(0.0) if "size" in signal else 1.0
    gross = pos * size
    denom = 1 + beta.abs()
    return pd.DataFrame({lead: gross / denom, partner: -gross * beta / denom}, index=signal.index)


def vol_forecast_to_size(annual_vol_forecast: pd.Series, target_vol: float = 0.10,
                         max_size: float = 2.0) -> pd.Series:
    """Volatility targeting: size = target / forecast, capped."""
    f = annual_vol_forecast.replace(0, np.nan)
    return (target_vol / f).clip(upper=max_size).fillna(0.0)


class WeightsFromCSV:
    """Wrap a precomputed weights CSV (date + one column per ticker) so it runs like a strategy."""

    def __init__(self, path: str):
        self.weights = read_signal_csv(path)
        self.meta = {"strategy": f"weights from {path}"}

    def fit(self, train_prices):
        return self

    def target_weights(self, prices):
        return self.weights.reindex(prices.index).fillna(0.0)
