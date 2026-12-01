"""Model-agnostic daily backtest engine.

THE CONTRACT (what any model must produce)
------------------------------------------
A DataFrame of TARGET WEIGHTS:
    index   = trading dates (same calendar as the price data)
    columns = tickers (any subset of the price columns; missing = 0)
    values  = signed fraction of portfolio equity to hold in that ticker
              (+0.5 = long 50% of equity, -0.5 = short 50% of equity)

The weight on date t must be computable from information available at the
CLOSE of date t. The engine then trades at that close and earns the return
from t to t+1 (i.e. it shifts weights by one day). So a model never needs
to lag itself -- it just must not peek at prices after t.

Two ways to plug a model in:
  1. A strategy object with .fit(train_prices) and .target_weights(prices)
     (see strategies.py for the placeholder).
  2. A precomputed weights DataFrame / CSV -> Backtester.run_weights(weights).
  For a pair model that outputs a spread position (-1/0/+1), see
  adapters.pair_signal_to_weights().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CostModel:
    commission_bps: float = 1.0     # per dollar traded
    slippage_bps: float = 4.0       # half-spread + impact, per dollar traded
    borrow_bps_annual: float = 50.0  # cost of holding shorts, per year

    @property
    def trade_bps(self) -> float:
        return self.commission_bps + self.slippage_bps


@dataclass
class BacktestResult:
    returns: pd.Series          # daily net strategy returns
    gross_returns: pd.Series    # before costs
    positions: pd.DataFrame     # weights actually held over (t-1, t]
    turnover: pd.Series         # sum |change in weights| traded at each close
    costs: pd.Series
    target_weights: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    def slice(self, start=None, end=None) -> "BacktestResult":
        s = slice(start, end)
        return BacktestResult(self.returns.loc[s], self.gross_returns.loc[s], self.positions.loc[s],
                              self.turnover.loc[s], self.costs.loc[s], self.target_weights.loc[s], self.meta)


class Backtester:
    def __init__(self, prices: pd.DataFrame, costs: CostModel | None = None, max_gross: float = 3.0):
        self.prices = prices.sort_index()
        self.asset_returns = self.prices.pct_change().fillna(0.0)
        self.costs = costs or CostModel()
        self.max_gross = max_gross

    def run(self, strategy, train_end) -> BacktestResult:
        """Fit on data up to train_end, then generate weights over the full history."""
        strategy.fit(self.prices.loc[:train_end])
        weights = strategy.target_weights(self.prices)
        res = self.run_weights(weights)
        res.meta.update(getattr(strategy, "meta", {}))
        return res

    def run_weights(self, weights: pd.DataFrame) -> BacktestResult:
        w = self._clean(weights)
        held = w.shift(1).fillna(0.0)                      # weights decided at t-1 close, held over (t-1, t]
        gross_ret = (held * self.asset_returns).sum(axis=1)
        turnover = w.diff().abs().sum(axis=1)
        turnover.iloc[0] = w.iloc[0].abs().sum()
        # Trading cost is paid at the close where we trade (t), so it hits day t+1's P&L.
        trade_cost = (turnover * self.costs.trade_bps / 1e4).shift(1).fillna(0.0)
        short_exposure = held.clip(upper=0).abs().sum(axis=1)
        borrow_cost = short_exposure * self.costs.borrow_bps_annual / 1e4 / 252
        cost = trade_cost + borrow_cost
        return BacktestResult(gross_ret - cost, gross_ret, held, turnover, cost, w)

    def _clean(self, weights: pd.DataFrame) -> pd.DataFrame:
        if isinstance(weights, pd.Series):
            raise TypeError("weights must be a DataFrame with one column per ticker")
        unknown = set(weights.columns) - set(self.prices.columns)
        if unknown:
            raise ValueError(f"weights reference tickers with no price data: {sorted(unknown)}")
        w = weights.reindex(index=self.prices.index, columns=self.prices.columns).fillna(0.0)
        if not np.isfinite(w.values).all():
            raise ValueError("weights contain inf")
        gross = w.abs().sum(axis=1)
        scale = (self.max_gross / gross).clip(upper=1.0).fillna(1.0)  # leverage cap
        return w.mul(scale, axis=0)


def check_no_lookahead(strategy, prices: pd.DataFrame, train_end, n_checks: int = 5, tol: float = 1e-9):
    """Recompute weights on truncated histories; weights up to each cut must not change.

    If they do, the model is using future prices. Returns (ok, details).
    """
    strategy.fit(prices.loc[:train_end])
    full = strategy.target_weights(prices)
    after = prices.index[prices.index > pd.Timestamp(train_end)]
    cuts = after[np.linspace(len(after) * 0.1, len(after) - 2, n_checks).astype(int)]
    bad = []
    for cut in cuts:
        part = strategy.target_weights(prices.loc[:cut])
        diff = (full.loc[:cut].reindex_like(part).fillna(0) - part.fillna(0)).abs().to_numpy().max()
        if diff > tol:
            bad.append((str(cut.date()), float(diff)))
    return (len(bad) == 0), bad
