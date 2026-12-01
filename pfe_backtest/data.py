"""Price loading.

Three sources, all returning the same thing: a DataFrame of daily *adjusted*
close prices, indexed by date, one column per ticker.

    load_prices("yfinance", tickers, start, end)   # needs internet + `pip install yfinance`
    load_prices("csv:path/to/prices.csv")          # wide CSV: date column + one column per ticker
    load_prices("synthetic", tickers, start, end)  # simulated prices, ONLY for testing the engine
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_TICKERS = ["PFE", "MRK", "BMY", "JNJ", "ABBV", "LLY", "AMGN", "GILD", "XLV"]


def load_prices(source: str = "yfinance", tickers=None, start="2015-01-01", end=None,
                cache_csv: str | None = None) -> pd.DataFrame:
    tickers = list(tickers or DEFAULT_TICKERS)
    if source == "yfinance":
        prices = _from_yfinance(tickers, start, end)
        if cache_csv:
            prices.to_csv(cache_csv)
    elif source.startswith("csv:"):
        prices = _from_csv(source[4:])
        keep = [t for t in tickers if t in prices.columns]
        prices = prices[keep] if keep else prices
        prices = prices.loc[start:end] if end else prices.loc[start:]
    elif source == "synthetic":
        prices = synthetic_prices(tickers, start, end or "2026-11-30")
    else:
        raise ValueError(f"unknown source {source!r}")
    prices = prices.sort_index().dropna(how="all")
    # Drop tickers with too little history, then forward-fill tiny gaps only.
    prices = prices.loc[:, prices.notna().mean() > 0.95].ffill(limit=3).dropna()
    if "PFE" not in prices.columns:
        raise ValueError("PFE missing from price data")
    return prices


def _from_yfinance(tickers, start, end) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so CSV/synthetic runs don't need it
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    if df.dropna(how="all").empty:
        raise RuntimeError("yfinance returned no data (network blocked or rate-limited?). "
                           "Download prices another way and use --source csv:yourfile.csv")
    return df


def _from_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime", "timestamp")), df.columns[0])
    df[date_col] = pd.to_datetime(df[date_col])
    return df.set_index(date_col).apply(pd.to_numeric, errors="coerce")


def synthetic_prices(tickers, start="2015-01-01", end="2026-11-30", seed=7) -> pd.DataFrame:
    """Simulated prices for testing the engine. NOT real market data.

    A common 'healthcare factor' with volatility regimes drives every ticker.
    PFE and MRK share a mean-reverting (cointegrated) log spread; the other
    tickers just load on the factor, so pair selection has something to find.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    # Volatility regimes: calm 0.9%/day, stressed 2.2%/day, switching occasionally.
    regime = np.zeros(n)
    state = 0
    for i in range(n):
        if rng.random() < (0.004 if state == 0 else 0.02):
            state = 1 - state
        regime[i] = state
    vol = np.where(regime == 1, 0.022, 0.009)
    factor = np.cumsum(0.0002 + vol * rng.standard_normal(n))

    out = {}
    # Mean-reverting spread (half-life ~ 20 days) between PFE and MRK.
    phi = 0.5 ** (1 / 20)
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = phi * spread[i - 1] + 0.006 * (1 + regime[i]) * rng.standard_normal()
    mrk_idio = np.cumsum(0.004 * rng.standard_normal(n))
    log_mrk = np.log(60) + 0.9 * factor + mrk_idio
    out["MRK"] = log_mrk
    out["PFE"] = np.log(35) - 0.85 * np.log(60) + 0.85 * log_mrk + spread
    for i, t in enumerate(x for x in tickers if x not in ("PFE", "MRK")):
        beta = 0.6 + 0.1 * (i % 5)
        out[t] = np.log(50 + 10 * i) + beta * factor + np.cumsum(0.011 * rng.standard_normal(n))
    df = pd.DataFrame({t: np.exp(out[t]) for t in tickers if t in out}, index=dates)
    df.index.name = "date"
    return df
