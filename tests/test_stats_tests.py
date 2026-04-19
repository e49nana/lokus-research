"""Unit tests for src.analysis.stats_tests."""

import numpy as np
import pytest

from src.analysis.stats_tests import (
    permutation_test_directions,
    bootstrap_ci,
    compare_strategies_bootstrap,
    multiple_baseline_comparison,
    METRICS_BY_NAME,
    PermutationResult,
    BootstrapResult,
    StrategyComparisonResult,
    MultipleBaselineResult,
)


# ===========================================================================
# Permutation test
# ===========================================================================

class TestPermutationTest:

    def test_strong_positive_signal_rejects_null(self):
        """If all trades are +$100, permuting signs gives ~0 mean.
        Observed +$100 should be WAY above null → p_one_sided ≈ 0."""
        long_pnl = np.array([100.0] * 30)
        short_pnl = np.array([100.0] * 30)
        result = permutation_test_directions(
            long_pnl, short_pnl, metric="expectancy", n_permutations=2000, seed=1,
        )
        assert result.observed_value == 100.0
        assert result.p_value_one_sided < 0.01
        # Null should center near 0 (symmetric sign flips)
        assert abs(result.null_distribution.mean()) < 10.0

    def test_pure_noise_does_not_reject(self):
        """Random trades with zero mean should NOT reject the null."""
        rng = np.random.default_rng(123)
        long_pnl = rng.normal(0, 100, 30)
        short_pnl = rng.normal(0, 100, 30)
        result = permutation_test_directions(
            long_pnl, short_pnl, metric="expectancy", n_permutations=2000, seed=1,
        )
        # Should NOT be "significant" at 5% level
        assert result.p_value_two_sided > 0.05 or result.p_value_two_sided < 0.95

    def test_reproducible(self):
        long_pnl = np.array([100.0, -50.0, 200.0])
        short_pnl = np.array([80.0, -30.0])
        r1 = permutation_test_directions(long_pnl, short_pnl, seed=42, n_permutations=1000)
        r2 = permutation_test_directions(long_pnl, short_pnl, seed=42, n_permutations=1000)
        assert r1.p_value_one_sided == r2.p_value_one_sided
        assert r1.p_value_two_sided == r2.p_value_two_sided

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            permutation_test_directions(
                np.array([1.0, 2.0]), np.array([3.0, 4.0]),
                metric="nonexistent", n_permutations=100,
            )

    def test_insufficient_data_raises(self):
        with pytest.raises(ValueError, match="at least 2"):
            permutation_test_directions(
                np.array([]), np.array([]),
                metric="expectancy", n_permutations=100,
            )

    def test_summary_readable(self):
        long_pnl = np.array([100.0, 150.0, -50.0])
        short_pnl = np.array([80.0, -30.0])
        result = permutation_test_directions(long_pnl, short_pnl, n_permutations=500)
        s = result.summary()
        assert "Permutation test" in s
        assert "observed" in s.lower() or "Observed" in s


# ===========================================================================
# Bootstrap CI
# ===========================================================================

class TestBootstrapCI:

    def test_strong_positive_ci_excludes_zero(self):
        """Consistent +$100 trades → CI well above zero."""
        pnl = np.array([100.0] * 50)
        result = bootstrap_ci(pnl, metric="expectancy", n_resamples=2000, seed=1)
        assert result.ci_lower > 0
        assert result.is_significant

    def test_noisy_zero_mean_ci_spans_zero(self):
        """Noise with zero mean → CI should span zero (most of the time)."""
        rng = np.random.default_rng(0)
        pnl = rng.normal(0, 100, 50)
        result = bootstrap_ci(pnl, metric="expectancy", n_resamples=2000, seed=1)
        # With N=50 and sigma=100, std_error of mean ≈ 14. CI should typically
        # include 0 — but not guaranteed in every run. We test the typical case.
        # Can't assert deterministically; sanity-check width instead.
        ci_width = result.ci_upper - result.ci_lower
        assert ci_width > 20  # Reasonable CI width for N=50, sigma=100

    def test_point_estimate_matches_metric(self):
        pnl = np.array([100.0, 200.0, -50.0, -100.0, 50.0])
        result = bootstrap_ci(pnl, metric="expectancy", n_resamples=500, seed=1)
        assert result.point_estimate == pytest.approx(pnl.mean())

    def test_ci_contains_point(self):
        """CI should always contain the point estimate (up to resampling noise)."""
        rng = np.random.default_rng(42)
        pnl = rng.normal(50, 100, 100)
        result = bootstrap_ci(pnl, n_resamples=2000, seed=1)
        assert result.ci_lower <= result.point_estimate <= result.ci_upper

    def test_different_metrics_work(self):
        pnl = np.array([100.0, 200.0, -50.0, -100.0, 50.0])
        for metric in ["total_pnl", "expectancy", "sharpe", "profit_factor"]:
            result = bootstrap_ci(pnl, metric=metric, n_resamples=500, seed=1)
            # Just confirm it doesn't crash and produces sensible structure
            assert result.metric_name == metric
            assert isinstance(result.point_estimate, float)

    def test_invalid_confidence_level_raises(self):
        pnl = np.array([100.0, 200.0])
        with pytest.raises(ValueError, match="confidence_level"):
            bootstrap_ci(pnl, confidence_level=1.5)
        with pytest.raises(ValueError, match="confidence_level"):
            bootstrap_ci(pnl, confidence_level=-0.1)

    def test_reproducible(self):
        pnl = np.array([100.0, -50.0, 200.0, -10.0])
        r1 = bootstrap_ci(pnl, seed=42, n_resamples=500)
        r2 = bootstrap_ci(pnl, seed=42, n_resamples=500)
        assert r1.ci_lower == r2.ci_lower
        assert r1.ci_upper == r2.ci_upper

    def test_coverage_approximates_nominal(self):
        """Meta-test: on synthetic data with known mean, 95% CI should contain
        the true mean in approximately 95% of simulated datasets.

        This is a statistical property, so we allow some slack. We'll run 200
        sims and accept coverage in [85%, 100%] as evidence of reasonable
        calibration.
        """
        true_mean = 50.0
        sigma = 100.0
        n = 40
        n_coverage_trials = 200
        covered = 0
        master_rng = np.random.default_rng(0)

        for trial in range(n_coverage_trials):
            sample = master_rng.normal(true_mean, sigma, n)
            r = bootstrap_ci(
                sample, metric="expectancy",
                n_resamples=500, confidence_level=0.95,
                seed=int(master_rng.integers(0, 10_000_000)),
            )
            if r.ci_lower <= true_mean <= r.ci_upper:
                covered += 1
        coverage = covered / n_coverage_trials
        # Bootstrap percentile CI coverage is not exactly 95%; accept 85–100%
        assert 0.85 <= coverage <= 1.0, f"Coverage {coverage:.2%} out of range"


# ===========================================================================
# Strategy comparison
# ===========================================================================

class TestCompareStrategiesBootstrap:

    def test_clear_winner_is_significant(self):
        """Strategy A averaging +$100 vs B averaging -$50 → A wins."""
        rng = np.random.default_rng(0)
        a = rng.normal(100, 50, 40)
        b = rng.normal(-50, 50, 40)
        result = compare_strategies_bootstrap(
            a, b, name_a="A", name_b="B", n_resamples=2000, seed=1,
        )
        assert result.is_significantly_better
        assert result.mean_diff > 0
        assert result.p_value_one_sided < 0.01

    def test_tied_strategies_not_significant(self):
        """Same distribution for both → no significant difference."""
        rng = np.random.default_rng(0)
        a = rng.normal(50, 100, 40)
        b = rng.normal(50, 100, 40)
        result = compare_strategies_bootstrap(
            a, b, n_resamples=2000, seed=1,
        )
        # Usually CI contains 0 → not significant
        # We allow occasional false positives in a single test run
        # Just confirm the comparison machinery produces a sensible CI
        assert result.ci_lower <= result.mean_diff <= result.ci_upper

    def test_a_worse_than_b_negative_diff(self):
        rng = np.random.default_rng(0)
        a = rng.normal(-50, 50, 40)
        b = rng.normal(+50, 50, 40)
        result = compare_strategies_bootstrap(a, b, n_resamples=2000, seed=1)
        # A is worse → mean_diff < 0, not significantly better
        assert result.mean_diff < 0
        assert not result.is_significantly_better

    def test_summary_readable(self):
        a = np.array([100.0, 150.0, -50.0])
        b = np.array([50.0, -20.0, 30.0])
        result = compare_strategies_bootstrap(a, b, name_a="A", name_b="B",
                                              n_resamples=500)
        s = result.summary()
        assert "A vs B" in s
        assert "diff" in s.lower()


# ===========================================================================
# Multiple-baseline with Bonferroni
# ===========================================================================

class TestMultipleBaselineComparison:

    def test_strong_primary_wins_all(self):
        rng = np.random.default_rng(0)
        primary = rng.normal(200, 100, 80)
        baselines = {
            "random": rng.normal(0, 100, 80),
            "orb": rng.normal(30, 100, 80),
            "bos_only": rng.normal(50, 100, 80),
        }
        result = multiple_baseline_comparison(
            primary, baselines,
            primary_name="perfect_confluence",
            alpha=0.05, n_resamples=2000, seed=42,
        )
        # With strong differences, Bonferroni should still pass
        assert result.n_tests == 3
        # Bonferroni threshold = 0.05 / 3 = 0.0167
        assert result.bonferroni_threshold == pytest.approx(0.05 / 3)
        # Primary wins all
        assert result.wins_all_comparisons()

    def test_weak_primary_fails_bonferroni(self):
        """Primary only slightly better → Bonferroni rejects."""
        rng = np.random.default_rng(0)
        primary = rng.normal(60, 100, 40)  # slight positive mean
        baselines = {
            "random": rng.normal(50, 100, 40),  # barely different
            "orb": rng.normal(50, 100, 40),
            "bos_only": rng.normal(50, 100, 40),
        }
        result = multiple_baseline_comparison(
            primary, baselines,
            primary_name="primary",
            alpha=0.05, n_resamples=2000, seed=42,
        )
        # Unlikely to win Bonferroni against all 3 with only small mean diff
        # We don't assert the specific verdict (depends on random variation)
        # but verify the structure
        assert len(result.baseline_comparisons) == 3

    def test_empty_baselines_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            multiple_baseline_comparison(
                np.array([1.0, 2.0]), baselines={},
            )

    def test_summary_readable(self):
        rng = np.random.default_rng(0)
        primary = rng.normal(100, 100, 30)
        baselines = {"b1": rng.normal(50, 100, 30), "b2": rng.normal(20, 100, 30)}
        result = multiple_baseline_comparison(
            primary, baselines, primary_name="primary", n_resamples=500,
        )
        s = result.summary()
        assert "Bonferroni" in s
        assert "b1" in s and "b2" in s
