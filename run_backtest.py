#!/usr/bin/env python3
"""Run the PFE pairs + volatility backtest and write metrics, trades and charts.

Examples
  python run_backtest.py                                   # real data via yfinance, placeholder strategy
  python run_backtest.py --source csv:data/prices.csv      # your own price file
  python run_backtest.py --source synthetic                # simulated prices (engine test only)
  python run_backtest.py --signal-csv model_signal.csv --partner MRK   # team model as a pair signal
  python run_backtest.py --weights-csv model_weights.csv               # team model as ticker weights
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfe_backtest import (Backtester, CostModel, PlaceholderPairsVol, WeightsFromCSV,  # noqa: E402
                          check_no_lookahead, load_prices, pair_signal_to_weights,
                          read_signal_csv, summarize)
from pfe_backtest import plots  # noqa: E402
from pfe_backtest.metrics import fmt_table, trades_from_positions  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="yfinance", help="yfinance | csv:PATH | synthetic")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--train-end", default="2021-12-31", help="last day of the in-sample (fitting) period")
    p.add_argument("--tickers", default="PFE,MRK,BMY,JNJ,ABBV,LLY,AMGN,GILD,XLV")
    p.add_argument("--partner", default=None, help="force a pair partner instead of auto-selecting")
    p.add_argument("--slippage-bps", type=float, default=4.0)
    p.add_argument("--commission-bps", type=float, default=1.0)
    p.add_argument("--borrow-bps", type=float, default=50.0, help="annual short borrow cost")
    p.add_argument("--signal-csv", default=None, help="team model output: date,spread_position[,hedge_ratio,size]")
    p.add_argument("--weights-csv", default=None, help="team model output: date + one weight column per ticker")
    p.add_argument("--out", default=None, help="output folder (default outputs/<source>)")
    a = p.parse_args()

    tickers = a.tickers.split(",")
    tag = "synthetic" if a.source == "synthetic" else ("csv" if a.source.startswith("csv:") else "yfinance")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", tag)
    os.makedirs(out, exist_ok=True)

    prices = load_prices(a.source, tickers, a.start, a.end,
                         cache_csv=os.path.join(out, "prices_used.csv") if tag == "yfinance" else None)
    split = pd.Timestamp(a.train_end)
    oos_start = prices.index[prices.index > split][0]
    costs = CostModel(a.commission_bps, a.slippage_bps, a.borrow_bps)
    bt = Backtester(prices, costs)
    warning = "SIMULATED PRICES - engine test only, not real PFE results" if tag == "synthetic" else ""

    # ---------------- strategy ----------------
    diag = None
    if a.signal_csv or a.weights_csv:
        if a.weights_csv:
            strat = WeightsFromCSV(a.weights_csv)
        else:
            sig = read_signal_csv(a.signal_csv)
            partner = a.partner or "MRK"
            strat = WeightsFromCSV.__new__(WeightsFromCSV)
            strat.weights = pair_signal_to_weights(sig, "PFE", partner)
            strat.meta = {"strategy": f"team pair signal from {a.signal_csv}", "partner": partner}
        main_res = bt.run(strat, split)
        label = "Team model"
        variants = {}
        lookahead_ok, lookahead_bad = None, "not checkable for a precomputed CSV - confirm with the model's author"
    else:
        strat = PlaceholderPairsVol(partner=a.partner)
        main_res = bt.run(strat, split)
        diag = strat.diag
        label = f"Placeholder PFE/{strat.partner} (vol-sized + regime filter)"
        strat.pair_table.to_csv(os.path.join(out, "pair_ranking_train.csv"), index=False)
        lookahead_ok, lookahead_bad = check_no_lookahead(PlaceholderPairsVol(partner=strat.partner), prices, split)
        # Ablation: does the volatility component help?
        variants = {}
        for name, kw in {"No vol component": dict(vol_sizing=False, regime_filter=False),
                         "Vol sizing only": dict(vol_sizing=True, regime_filter=False),
                         "Vol sizing + regime filter": dict(vol_sizing=True, regime_filter=True)}.items():
            r = bt.run(PlaceholderPairsVol(partner=strat.partner, **kw), split)
            variants[name] = r

    bench = bt.run_weights(pd.DataFrame({"PFE": 1.0}, index=prices.index))

    # ---------------- metrics ----------------
    rows = {
        "Strategy IS": summarize(main_res.slice(None, split)),
        "Strategy OOS": summarize(main_res.slice(oos_start, None)),
        "PFE buy&hold OOS": summarize(bench.slice(oos_start, None)),
    }
    for name, r in variants.items():
        rows[f"{name} OOS"] = summarize(r.slice(oos_start, None))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "metrics.csv"))
    pretty = fmt_table(rows)
    pretty.to_csv(os.path.join(out, "metrics_pretty.csv"))

    trades = trades_from_positions(main_res.positions)
    trades.to_csv(os.path.join(out, "trades.csv"), index=False)
    pd.DataFrame({"strategy": main_res.returns, "pfe_buy_hold": bench.returns}).to_csv(
        os.path.join(out, "daily_returns.csv"))

    # ---------------- sensitivity (placeholder only) ----------------
    sens = cost_sens = None
    if diag is not None:
        lookbacks, entries = [20, 40, 60, 90, 120], [1.5, 2.0, 2.5, 3.0]
        is_tab = pd.DataFrame(index=pd.Index(entries, name="entry z"), columns=pd.Index(lookbacks, name="lookback (days)"), dtype=float)
        oos_tab = is_tab.copy()
        for lb in lookbacks:
            for ez in entries:
                r = bt.run(PlaceholderPairsVol(partner=strat.partner, lookback=lb, entry_z=ez), split)
                is_tab.loc[ez, lb] = summarize(r.slice(None, split))["sharpe"]
                oos_tab.loc[ez, lb] = summarize(r.slice(oos_start, None))["sharpe"]
        is_tab.to_csv(os.path.join(out, "sensitivity_sharpe_IS.csv"))
        oos_tab.to_csv(os.path.join(out, "sensitivity_sharpe_OOS.csv"))
        plots.heatmap(is_tab, os.path.join(out, "sensitivity_IS.png"), "In-sample Sharpe by parameters")
        plots.heatmap(oos_tab, os.path.join(out, "sensitivity_OOS.png"), "Out-of-sample Sharpe by parameters")
        sens = {"is_sharpe": is_tab.round(2).to_dict(), "oos_sharpe": oos_tab.round(2).to_dict()}
        cost_sens = {}
        for bps in [0, 5, 10, 20]:
            r = Backtester(prices, CostModel(0, bps, a.borrow_bps)).run(PlaceholderPairsVol(partner=strat.partner), split)
            cost_sens[f"{bps}bps"] = round(float(summarize(r.slice(oos_start, None))["sharpe"]), 2)
        pd.Series(cost_sens, name="OOS Sharpe").to_csv(os.path.join(out, "cost_sensitivity.csv"))

    # ---------------- charts ----------------
    suffix = f"  [{warning}]" if warning else ""
    curves = {label: main_res.returns, "PFE buy & hold": bench.returns}
    plots.equity_chart(curves, split, os.path.join(out, "equity_curve.png"), "Equity curve" + suffix)
    if variants:
        plots.equity_chart({k: v.returns.loc[oos_start:] for k, v in variants.items()}, oos_start,
                           os.path.join(out, "vol_component_ablation_OOS.png"),
                           "Out-of-sample: effect of the volatility component" + suffix)
    plots.drawdown_chart(main_res.returns, split, os.path.join(out, "drawdown.png"), "Strategy drawdown" + suffix)
    if diag is not None:
        plots.zscore_chart(diag, strat.entry_z, strat.exit_z, split, os.path.join(out, "spread_zscore.png"),
                           f"PFE/{strat.partner} spread z-score, position and volatility" + suffix)

    summary = {"warning": warning, "source": a.source, "data_start": str(prices.index[0].date()),
               "data_end": str(prices.index[-1].date()), "train_end": a.train_end,
               "oos_start": str(oos_start.date()), "costs": vars(costs), "meta": main_res.meta,
               "no_lookahead_check": {"passed": lookahead_ok, "details": lookahead_bad},
               "metrics": table.round(4).to_dict(), "sensitivity": sens, "cost_sensitivity_oos_sharpe": cost_sens}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(("\n*** " + warning + " ***\n") if warning else "")
    print(f"Data {summary['data_start']} to {summary['data_end']}; train to {a.train_end}; OOS from {summary['oos_start']}")
    print(f"Strategy: {main_res.meta}")
    print(f"No-lookahead check passed: {lookahead_ok} {lookahead_bad or ''}")
    print(pretty.to_string())
    if cost_sens:
        print("\nOOS Sharpe by slippage:", cost_sens)
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
