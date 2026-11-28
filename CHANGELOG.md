# Changelog

All notable changes to lokus-research are documented here. The format
follows Keep a Changelog and this project adheres to Semantic Versioning.

## [Unreleased]

### Added
- `docs/phase2a_torb.md` — written verdict of Phase 2a: frozen
  hypothesis, results vs baselines, bootstrap CI, Bonferroni test,
  walk-forward stability, gate check. Decision: **PIVOT**.
- `docs/figures/phase2a_torb_summary.png` and the script that rebuilds
  it from the notebook's printed values.

### Changed
- README status: Phase 2a closed.

## [0.2.0] — 2026-04-20

### Added
- `src/utils/atr.py` — True Range and ATR computation with a no-lookahead
  `atr_at_timestamp` accessor.
- `src/signals/torb.py` — Timely Opening Range Breakout signal detector,
  probe time parametric, one signal per trading day maximum, 15:30 ET
  cutoff.
- `src/backtest/engine_torb.py` — Backtest engine with ATR-scaled
  dynamic stop-loss, no take-profit, 15:30 ET force-flat exit. Result
  bundle mirrors `BacktestResult` for downstream reuse.
- `notebooks/10_phase2a_torb.ipynb` — Phase 2a orchestration on real
  Databento M1 for MES and MNQ.
- 49 new unit tests (ATR 16, TORB detector 18, TORB engine 15). Total
  test suite now at 428 tests.

### Tagged
- `v0.2.0-phase2a-scaffold` — scaffolding complete, notebook executed.

## [0.1.0] — 2026-04-19

### Added
- Full Phase 1a research pipeline: data loader, signal detector for
  Perfect Confluence (SMC pattern), trade simulator, backtest engine,
  three baselines (Random calibrated, ORB vanilla, BoS-only).
- Walk-forward splitter (4 folds + sealed holdout 2024-07 / 2025-07).
- Performance metrics module (Sharpe, Sortino, Calmar, CVaR, drawdown).
- Statistical significance tests: permutation, bootstrap CI, multi-
  baseline Bonferroni comparison.
- Failure mining pipeline: decision tree, SHAP, HDBSCAN clustering.
- Notebooks 00 through 05 covering data quality, signal exploration,
  baseline comparison, walk-forward stability, failure mining, and the
  final Phase 1a report.
- 379 unit tests.

### Findings
- Perfect Confluence on MES / MNQ / MYM M15 across 2020-2024-06 fails
  Bonferroni against all three baselines. Pooled expectancy net
  -\$16.10 / trade over 1774 trades. Gross expectancy +\$1.69 / trade
  (t-stat ~ 0.28) — statistically indistinguishable from zero. Fee
  drag alone is 8.9% of stop-loss risk.

### Tagged
- `v0.1.0-phase1a-complete`.
