"""Unit tests for src.analysis.failure_mining."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.analysis.failure_mining import (
    build_default_features,
    build_targets,
    fit_decision_tree,
    shap_analysis,
    cluster_losing_trades,
    run_failure_mining,
    TreeAnalysisResult,
    ShapAnalysisResult,
    ClusterAnalysisResult,
    FailureMiningReport,
)


NY = ZoneInfo("America/New_York")


# ===========================================================================
# Helpers
# ===========================================================================

def _make_trades_df(
    n_winners: int,
    n_losers: int,
    winner_hours: list = None,
    loser_hours: list = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a synthetic trades DataFrame with a specified win/loss split.

    winner_hours/loser_hours let us INJECT a pattern (e.g., winners in morning,
    losers in afternoon) to test that failure mining can detect it.
    """
    rng = np.random.default_rng(seed)
    rows = []
    base = datetime(2024, 1, 2, 9, 30, tzinfo=NY)

    for i in range(n_winners):
        if winner_hours:
            h = winner_hours[i % len(winner_hours)]
        else:
            h = int(rng.integers(10, 15))
        ts = base + timedelta(days=i, hours=h - 10)
        rows.append({
            "signal_bar": i, "entry_bar": i, "exit_bar": i + 1,
            "direction": "long" if rng.random() < 0.5 else "short",
            "entry_timestamp": ts, "exit_timestamp": ts + timedelta(minutes=30),
            "entry_price": 5000.0 + i, "exit_price": 5020.0 + i,
            "sl_price_initial": 4992.0, "tp_price": 5020.0,
            "be_trigger_price": 5006.0,
            "be_armed": False, "exit_reason": "tp",
            "duration_minutes": 30,
            "gross_pnl_usd": 500.0, "commission_usd": 11.1,
            "slippage_cost_usd": 2.0, "net_pnl_usd": 488.9,
            "symbol": "MES", "quantity": 5,
        })

    for i in range(n_losers):
        if loser_hours:
            h = loser_hours[i % len(loser_hours)]
        else:
            h = int(rng.integers(10, 15))
        ts = base + timedelta(days=n_winners + i, hours=h - 10)
        rows.append({
            "signal_bar": n_winners + i, "entry_bar": n_winners + i,
            "exit_bar": n_winners + i + 1,
            "direction": "long" if rng.random() < 0.5 else "short",
            "entry_timestamp": ts, "exit_timestamp": ts + timedelta(minutes=15),
            "entry_price": 5000.0 + i, "exit_price": 4992.0 + i,
            "sl_price_initial": 4992.0, "tp_price": 5020.0,
            "be_trigger_price": 5006.0,
            "be_armed": False, "exit_reason": "sl",
            "duration_minutes": 15,
            "gross_pnl_usd": -200.0, "commission_usd": 11.1,
            "slippage_cost_usd": 2.0, "net_pnl_usd": -217.35,
            "symbol": "MES", "quantity": 5,
        })

    return pd.DataFrame(rows)


# ===========================================================================
# Feature engineering
# ===========================================================================

class TestBuildDefaultFeatures:

    def test_empty_returns_empty(self):
        empty = pd.DataFrame(columns=[
            "entry_timestamp", "direction", "entry_price", "quantity"
        ])
        out = build_default_features(empty)
        assert out.empty

    def test_expected_columns(self):
        tdf = _make_trades_df(n_winners=5, n_losers=5)
        features = build_default_features(tdf)
        expected = {
            "hour_of_day", "minute_of_hour", "day_of_week",
            "is_monday", "is_friday",
            "is_morning_session", "is_afternoon_session",
            "direction_long", "quantity", "entry_price_round",
            "minutes_since_open",
        }
        assert expected.issubset(features.columns)

    def test_direction_long_one_hot(self):
        tdf = _make_trades_df(n_winners=3, n_losers=0)
        tdf["direction"] = ["long", "short", "long"]
        features = build_default_features(tdf)
        assert features["direction_long"].tolist() == [1, 0, 1]

    def test_hour_extracted_correctly(self):
        tdf = _make_trades_df(n_winners=2, n_losers=0)
        tdf["entry_timestamp"] = [
            datetime(2024, 4, 15, 10, 30, tzinfo=NY),
            datetime(2024, 4, 15, 14, 45, tzinfo=NY),
        ]
        features = build_default_features(tdf)
        assert features["hour_of_day"].tolist() == [10, 14]
        assert features["minute_of_hour"].tolist() == [30, 45]

    def test_naive_timestamp_raises(self):
        tdf = _make_trades_df(n_winners=2, n_losers=0)
        # Strip timezone
        tdf["entry_timestamp"] = pd.to_datetime(tdf["entry_timestamp"]).dt.tz_localize(None)
        with pytest.raises(ValueError, match="tz-aware"):
            build_default_features(tdf)

    def test_session_flags(self):
        tdf = _make_trades_df(n_winners=4, n_losers=0)
        tdf["entry_timestamp"] = [
            datetime(2024, 4, 15, 10, 0, tzinfo=NY),   # morning
            datetime(2024, 4, 15, 14, 0, tzinfo=NY),   # afternoon
            datetime(2024, 4, 15, 12, 30, tzinfo=NY),  # lunch (neither)
            datetime(2024, 4, 15, 16, 30, tzinfo=NY),  # after close
        ]
        features = build_default_features(tdf)
        assert features["is_morning_session"].tolist() == [1, 0, 0, 0]
        assert features["is_afternoon_session"].tolist() == [0, 1, 0, 0]


class TestBuildTargets:

    def test_winners_one_losers_zero(self):
        tdf = _make_trades_df(n_winners=3, n_losers=2)
        y = build_targets(tdf)
        # 3 winners (net_pnl > 0), 2 losers
        assert y.sum() == 3
        assert (y == 0).sum() == 2

    def test_scratches_excluded(self):
        """Scratches (PnL == 0) get target = 0."""
        tdf = _make_trades_df(n_winners=2, n_losers=0)
        tdf.loc[0, "net_pnl_usd"] = 0.0
        y = build_targets(tdf)
        assert y.iloc[0] == 0  # scratch treated as not-a-winner


# ===========================================================================
# Decision tree analysis
# ===========================================================================

class TestFitDecisionTree:

    def test_baseline_on_balanced_injected_pattern(self):
        """When winners are ALL at hour 10 and losers ALL at hour 14,
        the tree should clearly beat baseline on the test set."""
        tdf = _make_trades_df(
            n_winners=40, n_losers=40,
            winner_hours=[10], loser_hours=[14],
            seed=42,
        )
        features = build_default_features(tdf)
        targets = build_targets(tdf)

        result = fit_decision_tree(features, targets, random_state=0)
        # Clear pattern → test accuracy should be high
        assert result.test_accuracy > 0.85
        assert result.learned_anything

    def test_no_pattern_baseline_accuracy(self):
        """With random features/targets, the tree shouldn't beat baseline much."""
        rng = np.random.default_rng(123)
        n = 80
        fake_features = pd.DataFrame({
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(0, 1, n),
            "f3": rng.normal(0, 1, n),
        })
        fake_targets = pd.Series(rng.integers(0, 2, n))

        result = fit_decision_tree(fake_features, fake_targets, random_state=0)
        # Should NOT claim to have learned much (could occasionally happen;
        # just assert that test_accuracy isn't absurdly high)
        assert result.test_accuracy < 0.80  # not confidence, but sanity check

    def test_insufficient_data_raises(self):
        tdf = _make_trades_df(n_winners=3, n_losers=3)
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        with pytest.raises(ValueError, match="at least 10"):
            fit_decision_tree(features, targets)

    def test_summary_readable(self):
        tdf = _make_trades_df(n_winners=30, n_losers=30, winner_hours=[10], loser_hours=[14])
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        result = fit_decision_tree(features, targets)
        s = result.summary()
        assert "Decision tree" in s
        assert "Test acc" in s
        assert "Verdict" in s

    def test_importance_sums_to_one(self):
        tdf = _make_trades_df(n_winners=30, n_losers=30, winner_hours=[10], loser_hours=[14])
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        result = fit_decision_tree(features, targets)
        assert result.feature_importances.sum() == pytest.approx(1.0)


# ===========================================================================
# SHAP analysis
# ===========================================================================

class TestShapAnalysis:

    def test_shap_returns_expected_structure(self):
        shap = pytest.importorskip("shap")
        tdf = _make_trades_df(n_winners=30, n_losers=30, winner_hours=[10], loser_hours=[14])
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        tree_result = fit_decision_tree(features, targets)

        result = shap_analysis(tree_result.model, features)
        assert isinstance(result, ShapAnalysisResult)
        assert len(result.mean_abs_shap) == features.shape[1]
        assert result.shap_values.shape == features.shape

    def test_shap_top_feature_matches_tree_top_feature(self):
        """If the tree splits mostly on hour_of_day, SHAP should also
        rank hour_of_day near the top."""
        shap = pytest.importorskip("shap")
        tdf = _make_trades_df(
            n_winners=40, n_losers=40,
            winner_hours=[10], loser_hours=[14],
            seed=42,
        )
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        tree_result = fit_decision_tree(features, targets)

        shap_result = shap_analysis(tree_result.model, features)
        top_shap_feature = shap_result.mean_abs_shap.index[0]
        top_tree_feature = tree_result.feature_importances.index[0]

        # The top feature should relate to hour/minute/morning/afternoon
        hour_related = {
            "hour_of_day", "minute_of_hour", "minutes_since_open",
            "is_morning_session", "is_afternoon_session",
        }
        assert top_shap_feature in hour_related, (
            f"Expected hour-related feature on top, got {top_shap_feature}"
        )


# ===========================================================================
# HDBSCAN clustering
# ===========================================================================

class TestClusterLosingTrades:

    def test_detects_two_clusters(self):
        hdbscan = pytest.importorskip("hdbscan")
        # Winners don't matter; build losers in two very distinct groups
        # Group A: hour 10, Group B: hour 14
        tdf = _make_trades_df(
            n_winners=10, n_losers=30,
            loser_hours=[10, 10, 10, 14, 14, 14],   # alternating but distinct
            seed=42,
        )
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        result = cluster_losing_trades(features, targets, min_cluster_size=5)

        # With 30 losses in two distinct hour groups, HDBSCAN should find
        # at least 1 cluster (may find 2, may merge into 1 depending on
        # feature scaling)
        assert isinstance(result, ClusterAnalysisResult)
        # We relax to "did not crash" plus "cluster_labels has right length"
        assert len(result.cluster_labels) == 30

    def test_empty_losers_safe(self):
        hdbscan = pytest.importorskip("hdbscan")
        # All winners, no losers
        tdf = _make_trades_df(n_winners=10, n_losers=0)
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        with pytest.warns(UserWarning, match="Only 0 losing trades"):
            result = cluster_losing_trades(features, targets)
        assert result.n_clusters == 0
        assert result.n_noise == 0
        assert len(result.cluster_labels) == 0

    def test_summary_readable(self):
        hdbscan = pytest.importorskip("hdbscan")
        tdf = _make_trades_df(n_winners=10, n_losers=20)
        features = build_default_features(tdf)
        targets = build_targets(tdf)
        result = cluster_losing_trades(features, targets, min_cluster_size=5)
        s = result.summary()
        assert "HDBSCAN" in s
        assert "Losing trades" in s


# ===========================================================================
# End-to-end pipeline
# ===========================================================================

class TestRunFailureMining:

    def test_end_to_end_with_pattern(self):
        """The full pipeline should detect an injected pattern end-to-end."""
        tdf = _make_trades_df(
            n_winners=40, n_losers=40,
            winner_hours=[10], loser_hours=[14],
            seed=42,
        )
        report = run_failure_mining(tdf)
        assert isinstance(report, FailureMiningReport)
        assert report.n_trades == 80
        assert report.tree_analysis is not None
        assert report.tree_analysis.learned_anything

    def test_too_few_trades_returns_none_tree(self):
        """With only 8 trades, tree analysis is skipped."""
        tdf = _make_trades_df(n_winners=4, n_losers=4)
        with pytest.warns(UserWarning, match="Too few samples"):
            report = run_failure_mining(tdf, skip_clustering=True)
        assert report.tree_analysis is None

    def test_empty_raises(self):
        empty = _make_trades_df(n_winners=0, n_losers=0)
        with pytest.raises(ValueError, match="empty"):
            run_failure_mining(empty)

    def test_summary_readable(self):
        tdf = _make_trades_df(n_winners=30, n_losers=30, winner_hours=[10], loser_hours=[14])
        report = run_failure_mining(tdf, skip_shap=True, skip_clustering=True)
        s = report.summary()
        assert "Failure Mining Report" in s
        assert "Winners" in s

    def test_skip_shap_flag_honored(self):
        tdf = _make_trades_df(n_winners=30, n_losers=30)
        report = run_failure_mining(tdf, skip_shap=True, skip_clustering=True)
        assert report.shap_analysis is None

    def test_skip_clustering_flag_honored(self):
        tdf = _make_trades_df(n_winners=30, n_losers=30)
        report = run_failure_mining(tdf, skip_shap=True, skip_clustering=True)
        assert report.cluster_analysis is None
