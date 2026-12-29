# credit-cycle-mastering

Howard Marks argues in *Mastering the Market Cycle* that the availability of credit is among the most important drivers of economic cycles, and that it can swing quickly from "wide open" to nearly closed. This project tests that idea with free public data: do credit supply and liquidity conditions help predict where credit spreads go over the next 12 months?

## Data

All series come from FRED.

| Variable | Series | Used as |
|---|---|---|
| Credit spread | `BAA10Y` (Moody's Baa yield minus 10-year Treasury) | level; 6-month change |
| Bank lending standards | `DRTSCILM` (SLOOS, net share of banks tightening C&I loans to large and medium firms) | level; 12-month change |
| Money supply | `M2SL` | 12-month log growth |
| Yield curve | `T10Y2Y` (10-year minus 2-year Treasury) | level |
| Recessions | `USREC` | plot shading only |

The script prefers the ICE BofA high-yield spread (`BAMLH0A0HYM2`), but FRED now provides only a short history of it, so it falls back to `BAA10Y` when the history starts after 1998. `BAA10Y` is an investment-grade spread and reacts less to credit stress than a high-yield spread.

Daily series are averaged to monthly. SLOOS is quarterly and carried forward. Publication lags are applied (M2 one month, SLOOS two months), so each observation uses only data that was available at the time.

C&I loan growth (`BUSLOANS`) was tested and dropped: it is highly collinear with the yield curve (correlation -0.93 in the training sample) and was not significant.

## Method

Two targets, both measured 12 months ahead:

- **Spread change**: forward 12-month change in the spread, in log-percent.
- **Stress flag**: 1 if the spread rises more than 30 log-percent (about 35%) at any point in the next 12 months.

Models for each target:

- OLS (spread change) or logit (stress flag), with HAC standard errors because the 12-month windows overlap
- Ridge on the same standardized features
- A spread-only baseline: mean reversion, nothing else

Every model is scored by its skill against the spread-only baseline, `1 - MSE / MSE(baseline)`. For the stress flag the MSE is the Brier score. Ranking quality is reported as Spearman IC (spread change) and AUC (stress flag).

Validation:

- Fixed split: train to 2006, validation 2008-2014, test from 2016, with a 12-month purge gap between sessions. The test period is touched once, after refitting on train and validation.
- Blocked cross-validation: five contiguous eras held out in turn, each with a 12-month purge gap on both sides.

Ablation: each variable is added on its own to the spread-only baseline, to see which, if any, adds out-of-sample skill.

Lead-lag: Granger tests on quarterly changes check whether SLOOS, the spread and M2 lead or follow each other, in both directions. SLOOS is tested under two datings, the quarter of the survey and the quarter it describes, because each survey asks about the previous three months and the true timing falls between the two.

Diagnostics on the training sample: ADF and KPSS unit-root tests, correlation and VIF, Spearman, Welch t-test and Mann-Whitney screening, and residual tests.

Current reading: where each variable sits against its own history (percentiles), with plain labels for credit availability and credit price. It is not a forecast.

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env                    # then put your FRED API key in .env (optional; without a key the public CSV endpoint is used)
python cycle_clock.py                   # full run
python cycle_clock.py --current         # current reading only
```

The full run prints all tables and writes `predictions_y_chg.png`, `predictions_y_stress.png`, `coefficients.png` and `blocked_cv.png`.

## Reading the output

- **skill**: how much a model's squared error improves on the spread-only baseline. Above zero beats mean reversion, below zero is worse.
- **IC**: rank correlation between predictions and outcomes. 0 is no skill, 1 is perfect ranking.
- **AUC**: probability that a random stress month gets a higher score than a random calm month. 0.5 is a coin flip.
- **R2_oos / BSS**: accuracy against always forecasting the training average (or base rate). Negative means worse than that.
- **p-values**: use the HAC results. The 12-month windows overlap, so the screening p-values are too optimistic.
- **Ablation**: a variable is useful only if its skill is positive on test and in the CV mean, and it wins most eras.
- **Granger p-values**: below 0.05 at several adjacent lags suggests the first variable leads the second. An isolated small value among 24 tests is likely chance.

## Results

**Mean reversion dominates.** Over a 12-month horizon, the credit spread's own level is the only variable with reliable out-of-sample predictive value. Adding bank lending standards, M2 growth, the yield curve or spread momentum does not improve on a spread-only baseline.

**Spread change.** The full models (OLS, ridge) score negative skill against the baseline in validation (-0.46 and -0.39), in the 2016-2025 test (-1.19 and -0.83) and on average across five blocked-CV eras (-0.66 and -0.48). Adding any single variable to the baseline also fails to help: CV mean skill ranges from -0.01 to -0.32, and SLOOS changes and the curve beat the baseline in none of five eras.

**Stress flag.** The full models rank stress months somewhat better than the baseline (test AUC 0.64 vs 0.46; pooled out-of-fold AUC 0.61 vs 0.54), but their probabilities are no more accurate: CV mean Brier skill is -0.32 for the logit and -0.06 for the ridge. The in-sample logit is close to separation, with about 21 stress months in training, so its coefficients should not be read literally.

**Conclusion.** In sample, lending standards and the yield curve are strongly related to credit stress. Out of sample, that relationship does not survive, and it is weakest after 2019. The clock works better as a description of current credit conditions than as a forecasting model. With only a few distinct credit cycles in the data, small effects would be hard to detect, so this does not rule out a modest one.

**Lead-lag.** Quarterly Granger tests cannot establish whether lending standards lead or follow credit spreads. With SLOOS dated to the survey quarter, the spread helps predict SLOOS (p = 0.005 to 0.019 across lags 1-4) and SLOOS does not predict the spread. Dated to the quarter it describes, the result reverses: SLOOS predicts the spread (p < 0.001 at every lag) and the spread does not predict SLOOS. A one-quarter shift flips the direction, so the two move together within about a quarter and this data cannot resolve the order. The spread and M2 are more stable: changes in the spread help predict M2 changes under both datings (p = 0.003 to 0.032), while M2 changes do not predict the spread (p = 0.06 at lag 1, above 0.18 beyond). This is consistent with money growth responding to credit stress, not driving it.

These tests are in-sample, use about 145 quarterly observations dominated by 2008 and 2020, and do not account for publication lags. A significant in-sample lead of one quarter does not contradict the out-of-sample results above: SLOOS is published roughly six weeks after the quarter ends, so much of that lead is gone by the time it can be used.

## Limitations

- Few independent cycles. Even with spread-based targets there are only a handful of distinct stress episodes, so out-of-sample results are noisy.
- Overlapping 12-month windows inflate the screening p-values. Rely on the HAC results.
- Granger tests show predictive order, not causation, and quarterly data cannot resolve timing within a quarter.
- Some series are revised after release. The data are not point-in-time.
- This is research code, not investment advice.

## License

MIT. See `LICENSE`.
