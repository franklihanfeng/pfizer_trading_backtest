# Backtest conclusions: PFE pairs + volatility strategy

*Fill the brackets once the team's model has been run on real prices. The
"Example" lines show how each section reads, using the placeholder strategy on
**simulated** prices; delete them before presenting.*

## 1. Setup (one paragraph)

We backtested [model name] on daily adjusted prices from [start] to [end].
The model was fitted on [start]–[train end] and tested out of sample on
[OOS start]–[end]. It trades PFE against [partner] with a hedge ratio of
[beta], and sizes positions using [volatility method]. Costs assumed:
[x] bp per dollar traded plus [y] bp a year to borrow shares for shorts.
Signals are acted on the day after they are generated, so the test uses no future information.

> Example: placeholder on simulated prices, 2015-01 to 2026-11, fitted to end-2021,
> PFE vs MRK (beta 0.86), EWMA vol target 10%, 5 bp + 50 bp/yr borrow.

## 2. Headline result (out of sample)

| | Strategy | PFE buy & hold |
|---|---|---|
| Annualized return | [ ] | [ ] |
| Volatility | [ ] | [ ] |
| Sharpe | [ ] | [ ] |
| Max drawdown | [ ] | [ ] |
| Trades / win rate | [ ] | – |
| Time in market | [ ] | 100% |

One-sentence verdict: [The strategy did / did not add value over simply holding
PFE on a risk-adjusted basis, mainly because ...].

> Example: 6.2% a year at 5.4% vol (Sharpe 1.14, max drawdown -5.7%) vs PFE's
> 2.3% at 20% vol (Sharpe 0.21, drawdown -41%). 28 trades, 79% profitable,
> in the market 30% of days. It earns a smaller return with far lower risk, and
> the return barely depends on where PFE's price goes.

## 3. Did it hold up out of sample?

In-sample Sharpe [ ] vs out-of-sample Sharpe [ ]. [A big drop suggests overfitting;
similar numbers suggest the edge is real.]

> Example: 0.67 in sample, 1.14 out of sample, so no sign of overfitting.

## 4. Does the volatility component help?

| Out of sample | Sharpe | Max DD | Return |
|---|---|---|---|
| No vol component | [ ] | [ ] | [ ] |
| Vol sizing only | [ ] | [ ] | [ ] |
| Vol sizing + regime filter | [ ] | [ ] | [ ] |

[Conclusion on whether sizing by volatility and skipping high-vol periods improves
risk-adjusted returns, or just changes the amount of risk taken.]

> Example: no vol component had the best Sharpe (1.55); vol sizing raised return
> (7.2% vs 6.1%) by taking more risk; the regime filter cut 4 trades and slightly
> lowered Sharpe. On this data the vol component changes risk, not edge.

## 5. How fragile is it?

* **Parameters:** OOS Sharpe ranges from [ ] to [ ] across lookbacks 20–120 days and
  entry thresholds 1.5–3.0 (`sensitivity_OOS.png`). [A broad green area = robust; one
  lucky cell = fragile.]
* **Costs:** OOS Sharpe falls from [ ] at 0 bp to [ ] at 20 bp slippage.

> Example: short lookbacks (20 days) don't work (Sharpe about 0); 40–120 days all
> stay positive (0.35–1.63). Sharpe falls from 1.32 at 0 bp to 0.60 at 20 bp,
> so it survives realistic costs but is cost-sensitive.

## 6. Risks and caveats

* **Relationship breaks.** The pair is chosen on past data; if PFE and [partner]
  stop moving together (a patent cliff, a big acquisition, COVID-vaccine revenue in
  2021–23), the spread may not revert and losses run until the stop-loss.
* **Static hedge ratio** fitted once; it can drift.
* **Single pair, few trades** ([n] out of sample), so results carry wide uncertainty.
* **Model risk.** [Anything specific about the team's model: how it was tuned, which data it saw.]
* **Execution.** Close-to-close fills; real fills and short availability may be worse.

## 7. Recommendation

[What the team should do: e.g. use the strategy as a market-neutral overlay to the
PFE pitch, refine the hedge ratio, test more partners, or drop the volatility filter.]
