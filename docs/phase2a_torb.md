# Phase 2a — TORB replication on CME micro futures: verdict PIVOT

This note closes Phase 2a. Every number below comes from
`notebooks/10_phase2a_torb.ipynb`, executed on 2026-04-21 on Databento
CME M1 data. The holdout (2024-07 → 2025-07) was **not** opened.

## Question

Wang et al. (2019, *IEEE Access*) report that a Timely Opening Range
Breakout (TORB) is profitable on index futures. Does the result hold on
CME micro futures (MES, MNQ) from 2020 to mid-2024, after costs?

## Hypothesis and gate, frozen before touching the data

> On MES and MNQ, M1 data 2020-01 → 2024-06, a TORB strategy with a
> 1-minute probe at 9:30 ET, exit at 15:30 ET and a stop at
> ATR(14, M15) × 1.5 beats the ORB vanilla, Random calibrated and
> Perfect Confluence baselines at the Bonferroni threshold
> 0.05 / 3 = 0.0167, with expectancy ≥ +$5 per trade and a daily
> Sharpe ≥ 0.5.

| Parameter | Value (not optimised) |
|---|---|
| Symbols | MES, MNQ |
| Execution timeframe | M1 |
| Probe | 1 minute (9:30–9:31 ET), long and short |
| Stop-loss | ATR(14, M15) × 1.5; no take-profit |
| Exit | stop hit or 15:30 ET |
| Sizing | 5 micros |
| Walk-forward | 2020-01 → 2024-06, the 4 folds of Phase 1a |
| Gate for GO | passes Bonferroni **and** expectancy ≥ +$5 **and** daily Sharpe ≥ 0.5 |

## Results

Walk-forward region, MES and MNQ pooled. Baselines run on M15 as in
Phase 1a; the comparison is on per-trade P&L distributions.

| Strategy | Trades | Expectancy / trade | Total net P&L |
|---|---:|---:|---:|
| **TORB (M1)** | 2,284 | **−$17.97** | −$41,052.40 |
| Perfect Confluence | 856 | −$15.41 | −$13,191.60 |
| Random calibrated | 833 | −$20.84 | −$17,363.80 |
| ORB vanilla | 2,197 | −$11.57 | −$25,421.70 |

![Phase 2a summary](figures/phase2a_torb_summary.png)

- **Bootstrap**, 10,000 resamples: 95 % CI of the TORB expectancy =
  [−$47.07, +$12.12]. The interval contains zero.
- **Bonferroni comparison** (threshold 0.0167): vs Perfect Confluence
  −$2.56, p = 0.563; vs Random +$2.87, p = 0.431; vs ORB vanilla
  −$6.40, p = 0.658. TORB beats none of the three baselines.
- **Walk-forward stability**: 3 of 8 fold × symbol cells positive.
  MNQ fold 3 (+$17,294.60) carries most of the positive P&L.
- **Daily Sharpe** ≈ −0.03.

| Per symbol | Trades | Win rate | Avg win / avg loss | Net P&L |
|---|---:|---:|---:|---:|
| MES | 1,142 | 23.5 % | $694.12 / −$249.67 | −$32,188.70 |
| MNQ | 1,142 | 23.6 % | $1,297.50 / −$409.95 | −$8,863.70 |

## Gate check

| Criterion | Required | Observed | |
|---|---|---|---|
| Bonferroni vs 3 baselines | pass | fails all three | ✗ |
| Expectancy per trade | ≥ +$5 | −$17.97 | ✗ |
| Daily Sharpe | ≥ 0.5 | −0.03 | ✗ |

**Decision: PIVOT**, as set by the pre-registered rule.

## Reading the numbers

- **No edge after costs.** The point estimate is negative and TORB
  cannot be told apart from a calibrated random entry.
- **The payoff does not cover the hit rate.** About 76 % of trades end
  at the stop. With a win rate p ≈ 23.5 %, breaking even needs an
  average win / average loss ratio of (1 − p) / p ≈ 3.26. MES reaches
  2.78 and MNQ 3.17: MNQ comes close, which is why it loses less.
- **The few positive cells are not stable.** They depend on single
  folds rather than on a regime that repeats.
- **Consistent with Phase 1a.** Two simple technical patterns on US
  index micro futures show no edge after fees in this configuration.

Limits: a single, deliberately frozen parameter set; baselines on M15
against TORB on M1 (per-trade comparison only); costs as modelled by
`src/execution/trade_simulator.py`.

## Next steps

- The holdout stays sealed: each look at it burns part of its validity,
  and it is opened only after a GO.
- Candidate families for a next phase: regime detection,
  volatility-based strategies, or another instrument class. Not started.

The figure is rebuilt from the notebook's printed values with
`python docs/figures/make_phase2a_summary.py`.
