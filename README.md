# PFE pairs + volatility backtest engine

A small, model-agnostic daily backtester for the Pfizer (PFE) case. The team's
model plugs in through one simple contract (target weights per day); a clearly
labelled **placeholder** pairs-and-volatility strategy is included so the
engine can be tested end to end before the real model is ready.

> **Important:** the results currently in `outputs/synthetic/` come from
> **simulated prices**, because market-data sites (Yahoo Finance, Stooq,
> Nasdaq, etc.) were blocked from the environment this was built in. They prove
> the engine works; they say nothing about Pfizer. Run it once on your own
> machine (step 1 below) to get real-data results.

## Quick start

```bash
pip install -r requirements.txt
python run_backtest.py                 # real prices via yfinance, 2015 to today, train to 2021-12-31
```

Outputs go to `outputs/yfinance/` (prices used are cached there as `prices_used.csv`).

Other ways to run:

```bash
python run_backtest.py --source csv:my_prices.csv     # wide CSV: date + one adjusted-close column per ticker
python run_backtest.py --source synthetic             # simulated prices (engine test only)
python run_backtest.py --partner MRK                  # force the pair instead of auto-selecting
python run_backtest.py --train-end 2022-12-31         # move the in-sample / out-of-sample split
python run_backtest.py --slippage-bps 10              # harsher costs
```

## Defaults (chosen so nothing waits on a decision; all changeable by flag)

| Setting | Default | Why |
|---|---|---|
| Universe | PFE vs MRK, BMY, JNJ, ABBV, LLY, AMGN, GILD, XLV | Large-cap pharma peers + the healthcare ETF |
| Period | 2015-01-01 to latest | Long enough for several vol regimes incl. COVID |
| In-sample (fit) | 2015 to 2021-12-31 | Pair choice and hedge ratio fitted here only |
| Out-of-sample (test) | 2022 to latest | Never touched when fitting |
| Costs | 1 bp commission + 4 bp slippage per $ traded; 50 bp/yr short borrow | Conservative for liquid large caps |
| Leverage cap | 3x gross | Safety rail in the engine |

## Files

```
run_backtest.py            one command: data -> backtest -> metrics, charts, summary.json
pfe_backtest/engine.py     Backtester, CostModel, check_no_lookahead  (the core; model-agnostic)
pfe_backtest/strategies.py PLACEHOLDER pairs + volatility strategy, pair ranking
pfe_backtest/adapters.py   glue: pair signal CSV -> weights, vol forecast -> size, weights CSV
pfe_backtest/metrics.py    Sharpe, Sortino, max drawdown, win rates, turnover, exposure, trades
pfe_backtest/plots.py      equity, drawdown, z-score, sensitivity heatmaps
pfe_backtest/data.py       yfinance / CSV / synthetic price loaders
CONCLUSIONS_TEMPLATE.md    write-up to fill in once the real model is in
outputs/<source>/          results of each run
```

## How the engine avoids look-ahead

* A model outputs the weight it wants **at the close of day t**, using data up to t.
* The engine holds that weight over **t to t+1** (it shifts by one day itself), and
  charges trading costs on the day the trade happens.
* Pair selection and the hedge ratio are fitted on the in-sample period only.
* `check_no_lookahead()` re-runs the model on truncated histories and fails if any
  past weight changes, i.e. if the model peeked at the future. It runs automatically
  for strategy objects. (Tested: a deliberately cheating strategy fails it.)

## Plugging in the team's model

Pick whichever format the model already produces. **Do not lag the output yourself**;
the engine does it.

**Option A: a pair signal CSV** (simplest if the model is a pairs model)

```
date,spread_position,hedge_ratio,size
2022-01-03,0,0.85,1.0
2022-01-04,1,0.85,1.0
2022-01-05,-1,0.86,0.7
```
* `spread_position`: +1 long PFE / short partner, -1 the reverse, 0 flat (fractions allowed)
* `hedge_ratio` (optional): beta in log(PFE) = a + beta·log(partner)
* `size` (optional): gross exposure as a fraction of equity, e.g. from the volatility model

```bash
python run_backtest.py --signal-csv model_signal.csv --partner MRK
```

**Option B: a weights CSV** (any number of tickers)

```
date,PFE,MRK
2022-01-04,0.55,-0.45
```
```bash
python run_backtest.py --weights-csv model_weights.csv
```

**Option C: a Python object** with two methods, then `Backtester(prices).run(model, train_end)`:

```python
class TeamModel:
    def fit(self, train_prices):            # DataFrame of prices up to train_end
        ...
        return self
    def target_weights(self, prices):       # DataFrame of prices (any length)
        ...                                 # return DataFrame: index=dates, columns=tickers, signed weights
```
Option C also gets the automatic look-ahead check.

If the volatility part of the model only outputs a vol forecast,
`adapters.vol_forecast_to_size(forecast, target_vol=0.10)` turns it into the `size` column.

## What the placeholder does (not the team's model)

1. Ranks partners by Engle-Granger cointegration p-value on log prices (train only).
2. Hedge ratio = OLS slope of log(PFE) on log(partner) (train only, static).
3. Spread z-score with a 60-day rolling mean and std; enter at |z| ≥ 2, exit at |z| ≤ 0.5,
   stop out at |z| ≥ 4.
4. Volatility: sizes the position to a 10% annual vol target using an EWMA (λ = 0.94,
   RiskMetrics; the simplest GARCH-type estimate), capped at 2x; and blocks new entries when
   PFE's 20-day vol is above its trailing-year 80th percentile.
5. Also runs three variants (no vol component, vol sizing only, sizing + regime filter)
   so you can say whether the volatility component earns its place.

## Outputs of each run

`metrics_pretty.csv` (main table), `metrics.csv`, `summary.json`, `trades.csv`,
`daily_returns.csv`, `pair_ranking_train.csv`, `sensitivity_sharpe_IS/OOS.csv`,
`cost_sensitivity.csv`, and charts: `equity_curve.png`, `drawdown.png`,
`spread_zscore.png`, `vol_component_ablation_OOS.png`, `sensitivity_IS.png`,
`sensitivity_OOS.png`.

## Known simplifications

* Daily close-to-close, rebalanced to target weights each day (no intraday, no partial fills).
* Adjusted closes, so dividends are reinvested in the price series.
* Static hedge ratio; a rolling or Kalman hedge ratio would adapt to regime changes.
* One pair at a time; no portfolio of pairs.
* Sharpe uses a 0% risk-free rate by default (`summarize(result, rf_annual=...)` to change).
