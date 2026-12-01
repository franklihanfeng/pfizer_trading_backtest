"""PLACEHOLDER strategy -- a stand-in so the engine can be tested end to end.

This is NOT the team's model. Replace it with the real model once it is
finished (see README, "Plugging in the team's model").

What it does
  1. Pair selection (train data only): for each candidate, Engle-Granger
     cointegration test of log(PFE) vs log(candidate); pick the lowest p-value.
  2. Static hedge ratio beta from an OLS of log(PFE) on log(partner), train only.
  3. Spread = log(PFE) - beta * log(partner); rolling z-score (causal).
     Enter long spread (long PFE / short partner) when z < -entry_z,
     short spread when z > +entry_z, exit when |z| < exit_z, stop out at |z| > stop_z.
  4. Volatility component:
     - sizing: scale the position to a target annual volatility using an EWMA
       (RiskMetrics, lambda=0.94) estimate of the spread's volatility;
     - regime filter: no NEW entries while PFE's 20-day realized vol is above
       its own trailing-1-year 80th percentile.
Every rolling statistic uses data up to and including day t only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


def half_life(spread: pd.Series) -> float:
    s = spread.dropna()
    lag = s.shift(1).iloc[1:]
    delta = s.diff().iloc[1:]
    b = np.polyfit(lag.values, delta.values, 1)[0]
    return float(-np.log(2) / b) if b < 0 else np.inf


def rank_pairs(train_prices: pd.DataFrame, lead: str = "PFE", candidates=None) -> pd.DataFrame:
    logp = np.log(train_prices)
    candidates = [c for c in (candidates or train_prices.columns) if c != lead]
    rows = []
    for c in candidates:
        y, x = logp[lead], logp[c]
        beta, alpha = np.polyfit(x, y, 1)
        _, pval, _ = coint(y, x)
        rows.append({
            "partner": c,
            "coint_pvalue": pval,
            "hedge_ratio": beta,
            "return_corr": train_prices[[lead, c]].pct_change().corr().iloc[0, 1],
            "half_life_days": half_life(y - beta * x),
        })
    return pd.DataFrame(rows).sort_values("coint_pvalue").reset_index(drop=True)


class PlaceholderPairsVol:
    def __init__(self, lead="PFE", partner=None, candidates=None, lookback=60, entry_z=2.0,
                 exit_z=0.5, stop_z=4.0, vol_sizing=True, vol_target=0.10, max_size=2.0,
                 ewma_lambda=0.94, regime_filter=True, regime_window=20, regime_pct=0.80):
        self.lead, self.partner, self.candidates = lead, partner, candidates
        self.lookback, self.entry_z, self.exit_z, self.stop_z = lookback, entry_z, exit_z, stop_z
        self.vol_sizing, self.vol_target, self.max_size, self.lam = vol_sizing, vol_target, max_size, ewma_lambda
        self.regime_filter, self.regime_window, self.regime_pct = regime_filter, regime_window, regime_pct
        self.beta = None
        self.pair_table = None
        self.meta = {}
        self.diag = None

    # ---- fit: uses training prices only ----
    def fit(self, train_prices: pd.DataFrame):
        self.pair_table = rank_pairs(train_prices, self.lead, self.candidates)
        if self.partner is None:
            self.partner = self.pair_table.iloc[0]["partner"]
        y, x = np.log(train_prices[self.lead]), np.log(train_prices[self.partner])
        self.beta = float(np.polyfit(x, y, 1)[0])
        self.meta = {"strategy": "PLACEHOLDER pairs + volatility (not the team's model)",
                     "lead": self.lead, "partner": self.partner, "hedge_ratio": self.beta,
                     "train_start": str(train_prices.index[0].date()),
                     "train_end": str(train_prices.index[-1].date())}
        return self

    # ---- weights: causal on whatever price history it is given ----
    def target_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        a, b, beta = self.lead, self.partner, self.beta
        spread = np.log(prices[a]) - beta * np.log(prices[b])
        mu = spread.rolling(self.lookback).mean()
        sd = spread.rolling(self.lookback).std()
        z = (spread - mu) / sd

        # Return of one unit of gross exposure in the spread (long a, short b).
        wa, wb = 1 / (1 + abs(beta)), -beta / (1 + abs(beta))
        rets = prices[[a, b]].pct_change()
        unit_ret = (wa * rets[a] + wb * rets[b]).fillna(0)
        ewma_var = (unit_ret ** 2).ewm(alpha=1 - self.lam, adjust=False).mean()
        spread_vol = np.sqrt(ewma_var * 252)
        if self.vol_sizing:
            size = (self.vol_target / spread_vol).clip(upper=self.max_size)
            size[spread_vol <= 0] = 0.0
        else:
            size = pd.Series(1.0, index=prices.index)

        lead_vol = rets[a].rolling(self.regime_window).std() * np.sqrt(252)
        vol_cut = lead_vol.rolling(252, min_periods=126).quantile(self.regime_pct)
        high_vol = (lead_vol > vol_cut).fillna(False) if self.regime_filter else pd.Series(False, index=prices.index)

        pos = np.zeros(len(z))
        state = 0
        stopped = False
        zv, hv = z.to_numpy(), high_vol.to_numpy()
        for i in range(len(zv)):
            zi = zv[i]
            if np.isnan(zi):
                state = 0
            elif state == 0:
                if stopped and abs(zi) < self.exit_z:
                    stopped = False
                if not stopped and not hv[i]:
                    if zi <= -self.entry_z:
                        state = 1
                    elif zi >= self.entry_z:
                        state = -1
            else:
                if abs(zi) >= self.stop_z:
                    state, stopped = 0, True
                elif (state == 1 and zi >= -self.exit_z) or (state == -1 and zi <= self.exit_z):
                    state = 0
            pos[i] = state
        pos = pd.Series(pos, index=prices.index)

        gross = pos * size
        w = pd.DataFrame(0.0, index=prices.index, columns=[a, b])
        w[a] = gross * wa
        w[b] = gross * wb
        self.diag = pd.DataFrame({"spread": spread, "zscore": z, "spread_position": pos,
                                  "size": size, "spread_vol": spread_vol,
                                  "lead_vol": lead_vol, "high_vol_regime": high_vol})
        return w.fillna(0.0)
