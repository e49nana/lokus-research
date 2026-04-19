"""
Statistical significance tests for Lokus v1 Phase 1a.

Three core tests:

  1. Permutation test (randomize directions)
     H0: the direction of each signal is not informative.
     Under H0, randomizing long/short preserves timing but destroys any
     directional edge. We compare the observed PnL to the distribution
     of PnLs obtained by random permutations of directions.

  2. Bootstrap confidence intervals on metrics
     Resamples trades with replacement to estimate sampling distribution
     of metrics like expectancy, Sharpe, profit factor. Reports the
     percentile-based CI at the requested confidence level.

  3. Paired strategy comparison (vs. a baseline)
     Tests whether strategy A significantly outperforms strategy B on
     trade-by-trade PnL when they share the same bars. Implemented via
     bootstrap of the mean difference.

Important caveats documented in each function:
  - Permutation test is CONDITIONAL on timing: it tests direction, not
    whether the signal-picking algorithm itself is better than random bar
    selection. For the latter, a random baseline (see backtest.baselines)
    is the correct comparison.
  - Small sample sizes produce wide confidence intervals; don't over-read
    a significant-looking result from 30 trades.
  - All p-values are approximate by construction (number of simulations).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, List
import warnings

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers to apply metrics on arrays
# ---------------------------------------------------------------------------

def _total_pnl(pnl: np.ndarray) -> float:
    return float(pnl.sum())


def _expectancy(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return float("nan")
    return float(pnl.mean())


def _sharpe(pnl: np.ndarray) -> float:
    if len(pnl) < 2:
        return float("nan")
    m = pnl.mean()
    s = pnl.std(ddof=1)
    if s == 0:
        return float("nan")
    return float(m / s)


def _profit_factor(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return float("nan")
    gains = pnl[pnl > 0].sum()
    losses = -pnl[pnl < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


METRICS_BY_NAME: dict[str, Callable[[np.ndarray], float]] = {
    "total_pnl": _total_pnl,
    "expectancy": _expectancy,
    "sharpe": _sharpe,
    "profit_factor": _profit_factor,
}


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------

@dataclass
class PermutationResult:
    """Result of a direction-permutation significance test.

    Attributes:
        metric_name: name of the statistic tested (e.g. 'expectancy').
        observed_value: value of the statistic on the observed trades.
        null_distribution: array of values from the permutation samples.
        p_value_one_sided: fraction of null values >= observed (for positive
            edges) or <= observed (for negative edges). Tests the
            directional hypothesis.
        p_value_two_sided: fraction of |null - mean_null| >= |observed - mean_null|.
            Tests any directional deviation.
        n_permutations: number of permutation samples drawn.
    """
    metric_name: str
    observed_value: float
    null_distribution: np.ndarray
    p_value_one_sided: float
    p_value_two_sided: float
    n_permutations: int

    def summary(self) -> str:
        null = self.null_distribution
        return (
            f"Permutation test — {self.metric_name}\n"
            f"  Observed       : {self.observed_value:.4f}\n"
            f"  Null mean      : {null.mean():.4f}\n"
            f"  Null std       : {null.std(ddof=1):.4f}\n"
            f"  Null 5/50/95%  : {np.percentile(null, 5):.4f} / "
            f"{np.percentile(null, 50):.4f} / "
            f"{np.percentile(null, 95):.4f}\n"
            f"  p one-sided    : {self.p_value_one_sided:.4f}\n"
            f"  p two-sided    : {self.p_value_two_sided:.4f}\n"
            f"  N permutations : {self.n_permutations}"
        )


def permutation_test_directions(
    long_pnl: np.ndarray,
    short_pnl: np.ndarray,
    metric: str = "expectancy",
    n_permutations: int = 5000,
    seed: Optional[int] = 42,
) -> PermutationResult:
    """Test whether signal direction carries information.

    For each signal, the observed direction was either long or short with
    a specific PnL outcome. Under H0 (no directional edge), we could
    randomly re-label each signal's direction. The resulting PnL would
    use the long-outcome when relabeled long, or short-outcome when
    relabeled short — BUT we don't have counterfactual outcomes for the
    opposite direction.

    A practical alternative: given the observed trade PnLs (positive and
    negative mixed), permute the SIGN of each trade's PnL. This simulates
    "what if the direction had been random". If the observed metric is
    extreme vs. the permutation distribution, the directions WERE
    informative.

    This variant is sometimes called a "sign-flip permutation test".

    Args:
        long_pnl: PnL of trades that were taken LONG. (1D array)
        short_pnl: PnL of trades that were taken SHORT. (1D array)
        metric: 'total_pnl', 'expectancy', 'sharpe', or 'profit_factor'.
        n_permutations: number of random permutations.
        seed: RNG seed for reproducibility.

    Returns:
        PermutationResult.

    Note:
        With very few trades (< ~30), the null distribution is discrete
        and p-values may be coarse. Consider reporting this limitation.
    """
    if metric not in METRICS_BY_NAME:
        raise ValueError(
            f"Unknown metric {metric!r}. Available: {list(METRICS_BY_NAME)}"
        )
    fn = METRICS_BY_NAME[metric]

    all_pnl = np.concatenate([long_pnl, short_pnl])
    if len(all_pnl) < 2:
        raise ValueError(f"Need at least 2 trades; got {len(all_pnl)}.")

    observed = fn(all_pnl)
    rng = np.random.default_rng(seed)

    null_vals = np.empty(n_permutations, dtype=float)
    for k in range(n_permutations):
        # Flip signs randomly: half of trades on average have sign inverted
        signs = rng.choice([-1, 1], size=len(all_pnl))
        permuted = all_pnl * signs
        null_vals[k] = fn(permuted)

    # p-value one-sided: fraction of null >= observed (right tail)
    p_one = float((null_vals >= observed).mean())

    # Two-sided: fraction of |deviation from null mean| >= |observed deviation|
    null_mean = null_vals.mean()
    p_two = float(
        (np.abs(null_vals - null_mean) >= abs(observed - null_mean)).mean()
    )

    return PermutationResult(
        metric_name=metric,
        observed_value=observed,
        null_distribution=null_vals,
        p_value_one_sided=p_one,
        p_value_two_sided=p_two,
        n_permutations=n_permutations,
    )


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

@dataclass
class BootstrapResult:
    """Confidence interval for a metric via bootstrap resampling."""
    metric_name: str
    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    bootstrap_distribution: np.ndarray
    n_resamples: int

    @property
    def is_significant(self) -> bool:
        """True if the CI excludes zero (strict-positivity or negativity)."""
        return (self.ci_lower > 0) or (self.ci_upper < 0)

    def summary(self) -> str:
        sig = "SIGNIFICANT" if self.is_significant else "NOT significant"
        return (
            f"Bootstrap CI — {self.metric_name}\n"
            f"  Point estimate : {self.point_estimate:.4f}\n"
            f"  {self.confidence_level*100:.0f}% CI       : "
            f"[{self.ci_lower:.4f}, {self.ci_upper:.4f}]  ({sig})\n"
            f"  Resamples      : {self.n_resamples}"
        )


def bootstrap_ci(
    pnl: np.ndarray,
    metric: str = "expectancy",
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    seed: Optional[int] = 42,
) -> BootstrapResult:
    """Compute a bootstrap confidence interval on a metric.

    Percentile-based CI: resample trades with replacement n_resamples times,
    compute the metric on each sample, return the empirical [alpha/2, 1-alpha/2]
    percentiles.

    Args:
        pnl: PnL array.
        metric: metric name (see METRICS_BY_NAME).
        n_resamples: bootstrap sample count.
        confidence_level: e.g. 0.95 for a 95% CI.
        seed: RNG seed.

    Returns:
        BootstrapResult.
    """
    if metric not in METRICS_BY_NAME:
        raise ValueError(
            f"Unknown metric {metric!r}. Available: {list(METRICS_BY_NAME)}"
        )
    fn = METRICS_BY_NAME[metric]
    if len(pnl) < 2:
        raise ValueError(f"Need at least 2 trades; got {len(pnl)}.")
    if not 0 < confidence_level < 1:
        raise ValueError(
            f"confidence_level must be in (0, 1); got {confidence_level}"
        )

    point = fn(pnl)
    rng = np.random.default_rng(seed)

    n = len(pnl)
    distribution = np.empty(n_resamples, dtype=float)
    for k in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        sample = pnl[idx]
        distribution[k] = fn(sample)

    # Handle potential inf values in profit_factor bootstraps
    finite = distribution[np.isfinite(distribution)]
    alpha = 1 - confidence_level
    if len(finite) < 0.8 * n_resamples:
        warnings.warn(
            f"Bootstrap for {metric}: {n_resamples - len(finite)} non-finite "
            f"resamples ({(n_resamples - len(finite))/n_resamples:.1%}). "
            "CI may be unreliable."
        )
    lo = float(np.percentile(finite, 100 * alpha / 2))
    hi = float(np.percentile(finite, 100 * (1 - alpha / 2)))

    return BootstrapResult(
        metric_name=metric,
        point_estimate=point,
        ci_lower=lo,
        ci_upper=hi,
        confidence_level=confidence_level,
        bootstrap_distribution=distribution,
        n_resamples=n_resamples,
    )


# ---------------------------------------------------------------------------
# Paired strategy comparison
# ---------------------------------------------------------------------------

@dataclass
class StrategyComparisonResult:
    """Pairwise significance test of strategy A vs. strategy B.

    The test is on the mean difference of per-trade PnL. Since the two
    strategies may have different trade counts and different timings, we
    compare mean expectancy directly rather than pair trades.
    """
    name_a: str
    name_b: str
    mean_diff: float                      # expectancy_A - expectancy_B
    ci_lower: float
    ci_upper: float
    confidence_level: float
    p_value_one_sided: float              # P(diff >= 0 under H0 of no diff)
    n_resamples: int

    @property
    def is_significantly_better(self) -> bool:
        """True iff the CI on the difference is strictly positive."""
        return self.ci_lower > 0

    def summary(self) -> str:
        verdict = (
            f"{self.name_a} > {self.name_b}" if self.is_significantly_better
            else "not significant"
        )
        return (
            f"Strategy comparison: {self.name_a} vs {self.name_b}\n"
            f"  Mean diff (A - B) : ${self.mean_diff:,.2f}\n"
            f"  {self.confidence_level*100:.0f}% CI on diff : "
            f"[${self.ci_lower:,.2f}, ${self.ci_upper:,.2f}]\n"
            f"  p one-sided       : {self.p_value_one_sided:.4f}\n"
            f"  Verdict           : {verdict}"
        )


def compare_strategies_bootstrap(
    pnl_a: np.ndarray,
    pnl_b: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    seed: Optional[int] = 42,
) -> StrategyComparisonResult:
    """Test whether strategy A has higher expectancy than strategy B.

    Uses bootstrap of the difference of means (independent samples).

    Args:
        pnl_a, pnl_b: per-trade PnL arrays for the two strategies.
        name_a, name_b: labels used in output.
        n_resamples, confidence_level, seed: as usual.

    Returns:
        StrategyComparisonResult with CI on the mean difference.
    """
    if len(pnl_a) < 2 or len(pnl_b) < 2:
        raise ValueError(
            f"Need at least 2 trades per strategy; got {len(pnl_a)} vs {len(pnl_b)}."
        )

    observed_diff = float(pnl_a.mean() - pnl_b.mean())
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_resamples, dtype=float)
    for k in range(n_resamples):
        sa = pnl_a[rng.integers(0, len(pnl_a), size=len(pnl_a))]
        sb = pnl_b[rng.integers(0, len(pnl_b), size=len(pnl_b))]
        diffs[k] = sa.mean() - sb.mean()

    alpha = 1 - confidence_level
    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))

    # One-sided p-value: under the null (no difference), how often would we
    # see a diff as large as observed? We use a simple permutation-style
    # approximation: fraction of resamples where diff <= 0 (i.e. A fails
    # to beat B on that resample).
    p_one = float((diffs <= 0).mean())

    return StrategyComparisonResult(
        name_a=name_a,
        name_b=name_b,
        mean_diff=observed_diff,
        ci_lower=lo,
        ci_upper=hi,
        confidence_level=confidence_level,
        p_value_one_sided=p_one,
        n_resamples=n_resamples,
    )


# ---------------------------------------------------------------------------
# Multiple-testing aware: compare A against multiple baselines
# ---------------------------------------------------------------------------

@dataclass
class MultipleBaselineResult:
    """Compare one strategy against several baselines, with Bonferroni correction.

    When we run k independent comparison tests, the family-wise error rate
    is inflated. Bonferroni adjusts each individual p-value by multiplying
    by k (or equivalently, requires p < alpha/k per test). It's
    conservative but simple and defensible.
    """
    primary_name: str
    baseline_comparisons: List[StrategyComparisonResult]
    n_tests: int
    alpha: float
    bonferroni_threshold: float     # alpha / n_tests

    def wins_all_comparisons(self) -> bool:
        """True iff primary beats EVERY baseline under the Bonferroni threshold."""
        return all(
            cmp.p_value_one_sided < self.bonferroni_threshold
            for cmp in self.baseline_comparisons
        )

    def summary(self) -> str:
        lines = [
            f"Multiple-baseline comparison: {self.primary_name}",
            f"  {self.n_tests} baselines, alpha={self.alpha},"
            f" Bonferroni p-threshold={self.bonferroni_threshold:.4f}",
            "",
        ]
        for cmp in self.baseline_comparisons:
            significant_bf = cmp.p_value_one_sided < self.bonferroni_threshold
            marker = "✓" if significant_bf else "✗"
            lines.append(
                f"  {marker} vs {cmp.name_b:20s} "
                f"mean diff ${cmp.mean_diff:>+8.2f}  "
                f"p={cmp.p_value_one_sided:.4f}"
            )
        overall = (
            "PASSES Bonferroni" if self.wins_all_comparisons() else
            "FAILS Bonferroni"
        )
        lines.append("")
        lines.append(f"  Overall: {overall}")
        return "\n".join(lines)


def multiple_baseline_comparison(
    primary_pnl: np.ndarray,
    baselines: dict[str, np.ndarray],
    primary_name: str = "primary",
    alpha: float = 0.05,
    n_resamples: int = 5000,
    seed: Optional[int] = 42,
) -> MultipleBaselineResult:
    """Run pairwise comparisons of `primary` against each baseline with
    Bonferroni correction for the multiple-testing.

    Args:
        primary_pnl: per-trade PnL of the primary strategy (e.g. PC).
        baselines: dict name → per-trade PnL for each baseline.
        primary_name: label.
        alpha: family-wise error rate.

    Returns:
        MultipleBaselineResult.
    """
    n_tests = len(baselines)
    if n_tests == 0:
        raise ValueError("Need at least one baseline to compare against.")
    bonferroni = alpha / n_tests

    comparisons = []
    for i, (name, bpnl) in enumerate(baselines.items()):
        # Vary seed slightly for each comparison for independence of draws
        cmp = compare_strategies_bootstrap(
            primary_pnl, bpnl,
            name_a=primary_name, name_b=name,
            n_resamples=n_resamples,
            seed=(seed + i) if seed is not None else None,
        )
        comparisons.append(cmp)

    return MultipleBaselineResult(
        primary_name=primary_name,
        baseline_comparisons=comparisons,
        n_tests=n_tests,
        alpha=alpha,
        bonferroni_threshold=bonferroni,
    )
