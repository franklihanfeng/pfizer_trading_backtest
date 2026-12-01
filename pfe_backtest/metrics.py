"""Performance metrics. All assume daily data and 252 trading days a year."""
from __future__ import annotations

import numpy as np
import pandas as pd

TDAYS = 252


def drawdown(returns: pd.Series) -> pd.Series:
    eq = (1 + returns).cumprod()
    return eq / eq.cummax() - 1


def trades_from_positions(positions: pd.DataFrame, lead: str = "PFE") -> pd.DataFrame:
    """A trade = a run of days with a non-zero position of the same sign in `lead`."""
    pos = positions[lead] if lead in positions else positions.sum(axis=1)
    sign = np.sign(pos.round(12))
    run_id = (sign != sign.shift()).cumsum()
    rows = []
    for _, block in sign.groupby(run_id):
        if block.iloc[0] == 0:
            continue
        rows.append({"entry": block.index[0], "exit": block.index[-1],
                     "side": "long PFE leg" if block.iloc[0] > 0 else "short PFE leg",
                     "days": len(block)})
    return pd.DataFrame(rows, columns=["entry", "exit", "side", "days"])


def summarize(result, rf_annual: float = 0.0, lead: str = "PFE") -> dict:
    r = result.returns
    n = len(r)
    if n == 0:
        return {}
    ex = r - rf_annual / TDAYS
    total = (1 + r).prod() - 1
    years = n / TDAYS
    cagr = (1 + total) ** (1 / years) - 1 if total > -1 else -1.0
    vol = r.std() * np.sqrt(TDAYS)
    downside = ex[ex < 0].std() * np.sqrt(TDAYS)
    dd = drawdown(r)
    in_mkt = result.positions.abs().sum(axis=1) > 1e-12

    trades = trades_from_positions(result.positions, lead)
    trade_pnl = []
    for _, t in trades.iterrows():
        trade_pnl.append((1 + r.loc[t["entry"]:t["exit"]]).prod() - 1)
    trade_pnl = np.array(trade_pnl)

    return {
        "start": str(r.index[0].date()), "end": str(r.index[-1].date()), "days": n,
        "total_return": total,
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": ex.mean() / r.std() * np.sqrt(TDAYS) if r.std() > 0 else np.nan,
        "sortino": ex.mean() * TDAYS / downside if downside > 0 else np.nan,
        "max_drawdown": dd.min(),
        "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "daily_win_rate": (r[in_mkt] > 0).mean() if in_mkt.any() else np.nan,
        "n_trades": int(len(trades)),
        "trade_win_rate": float((trade_pnl > 0).mean()) if len(trade_pnl) else np.nan,
        "avg_trade_return": float(trade_pnl.mean()) if len(trade_pnl) else np.nan,
        "avg_holding_days": float(trades["days"].mean()) if len(trades) else np.nan,
        "ann_turnover": result.turnover.mean() * TDAYS,
        "exposure_pct_days": in_mkt.mean(),
        "avg_gross_when_in": result.positions.abs().sum(axis=1)[in_mkt].mean() if in_mkt.any() else 0.0,
        "total_costs": result.costs.sum(),
    }


def fmt_table(rows: dict[str, dict]) -> pd.DataFrame:
    """rows: {label: summarize(...)} -> readable DataFrame."""
    df = pd.DataFrame(rows)
    pct = ["total_return", "cagr", "ann_vol", "max_drawdown", "daily_win_rate", "trade_win_rate",
           "avg_trade_return", "exposure_pct_days", "total_costs"]
    out = df.copy().astype(object)
    for k in df.index:
        for c in df.columns:
            v = df.loc[k, c]
            if isinstance(v, (float, np.floating)) and not np.isnan(v):
                out.loc[k, c] = f"{v:.1%}" if k in pct else f"{v:.2f}"
    return out
