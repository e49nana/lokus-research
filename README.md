# lokus-research

Research repo for Lokus, a systematic trading study on CME micro futures.

Two research phases have been closed here, both testing whether specific
intraday breakout patterns have a defensible statistical edge on
MES / MNQ / MYM. The methodology is deliberately strict — parameters are
frozen before touching data, baselines are compared with a Bonferroni
correction, and a portion of the sample is kept sealed for out-of-sample
validation.

## Status

- Phase 1a — **Closed**. Perfect Confluence (SMC pattern) on M15 has no
  edge after fees. Gross expectancy is a coin-flip (+$1.69 / trade,
  t-stat ≈ 0.28), fee drag alone accounts for the negative net. Tagged
  `v0.1.0-phase1a-complete`.
- Phase 2a — **Closed, verdict PIVOT**. TORB replication after
  Wang et al. 2019 (IEEE Access) on MES / MNQ M1: expectancy −$17.97 /
  trade (95 % bootstrap CI [−$47.07, +$12.12]), fails Bonferroni against
  all three baselines, 3 of 8 walk-forward cells positive. Full write-up:
  [`docs/phase2a_torb.md`](docs/phase2a_torb.md).
- Holdout — 2024-07 to 2025-07 remains sealed. Not opened until a
  candidate passes walk-forward validation.

![Phase 2a summary](docs/figures/phase2a_torb_summary.png)

## What lives where

    src/
      signals/         Signal detectors (Perfect Confluence, TORB)
      backtest/        Engines, baselines, walk-forward splitter
      execution/       Trade simulator (fills, slippage, commissions)
      analysis/        Metrics, statistical tests, failure mining
      utils/           ATR, contract specs, resampling, time utils
    tests/             428 tests as of v0.2.0
    notebooks/
      00-05_*          Phase 1a pipeline (data check to final report)
      10_phase2a_torb  Phase 2a orchestration

## Setup

Python 3.11 or 3.12 (the pinned `pyarrow` has no wheels for 3.13).

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q                              # 428 passed, ~20 s

The unit tests need no market data: they build synthetic bars. Line
coverage of `src/` is 95 % (`pytest --cov=src`).

## Reproducing Phase 1a

The five notebooks in `notebooks/00_*` through `notebooks/05_*` are
meant to be run in order on Databento CME M15 data. The final
verdict is written in `05_phase1a_report.ipynb`.

## Reproducing Phase 2a

`notebooks/10_phase2a_torb.ipynb` runs TORB (probe time = 1 min) on M1
Databento data with an ATR-scaled stop and a 15:30 ET force-flat exit,
and compares it to the three Phase 1a baselines under Bonferroni α = 0.0167.

## Data

Data is not versioned in this repo. All raw Parquets live under
`data/raw/` and processed frames under `data/processed/`, both in
`.gitignore`. The download scripts in `scripts/` reproduce the dataset
from Databento given valid credentials.

## Methodology notes

- No parameter tuning after seeing test-fold data.
- No multiple hypotheses tested on the same walk-forward slice.
- Baselines are always Random calibrated, ORB vanilla, and one strategy-
  specific comparison.
- Statistical tests use bootstrap CIs (10k resamples) and a Bonferroni-
  corrected multi-baseline comparison.

## License

MIT — see `LICENSE`.
