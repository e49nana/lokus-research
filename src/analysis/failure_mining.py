"""
Failure mining for Lokus v1 Phase 1a.

Exploratory analysis of losing trades to identify systematic failure modes
that could become candidate filters in phase 1b.

Three techniques, in order of increasing sophistication:

  1. Decision tree on winner/loser classification
     Simple, interpretable. Train on a subset, evaluate on held-out trades.
     Outputs the top split conditions that separate winners from losers.

  2. SHAP values on the fitted tree (or any compatible model)
     Decomposes each prediction into feature contributions. Reveals which
     features matter globally AND per-trade.

  3. HDBSCAN clustering of losing-trade features
     Unsupervised grouping of losses. If the losses cluster naturally into
     distinct groups, each cluster is a candidate "failure mode" worth
     investigating.

Critical methodological discipline:
  - Train/test split is mandatory. Any classifier fitted on ALL trades and
    then reported as "predicting losses at 85% accuracy" is overfitted.
  - The features must be BUILDABLE AT SIGNAL TIME with no lookahead.
    Time-of-day, recent volatility, hour of week — all OK. Future price,
    post-trade PnL — NOT OK as features (they leak the answer).
  - Conclusions from failure mining are HYPOTHESES for phase 1b, not
    modifications to be deployed on phase 1a's frozen strategy.

All functions in this module assume the input is a trades DataFrame
produced by BacktestEngine.trades_df(). Feature engineering can be
extended externally (see build_default_features for the minimal set).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
import warnings

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_default_features(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Build a DEFAULT set of lookahead-free features per trade.

    These features are all derivable from the entry-bar context only —
    no use of exit_price, exit_reason, pnl, or other post-trade info.

    Returns a DataFrame indexed like trades_df with columns:
        - hour_of_day      (0-23, from NY tz entry_timestamp)
        - minute_of_hour   (0-59)
        - day_of_week      (0=Monday to 6=Sunday)
        - is_monday, is_friday  (one-hots for the extreme days)
        - is_morning_session (0/1, 09:30-12:00 ET)
        - is_afternoon_session (0/1, 13:30-15:30 ET)
        - direction_long   (0/1)
        - quantity         (int)
        - entry_price_round  (entry_price rounded for binning; useful for tree)
        - signal_to_entry_points (0 here; placeholder for future ext)
        - bars_since_session_open (hour_of_day-based proxy)

    Additional features (e.g., VWAP distance, ATR at signal time) should
    be added by the caller with more context than the trades DataFrame alone.
    """
    if trades_df.empty:
        return pd.DataFrame()

    df = trades_df.copy()

    # Ensure entry_timestamp is tz-aware and convertible to NY
    ts = pd.to_datetime(df["entry_timestamp"])
    if ts.dt.tz is None:
        raise ValueError("entry_timestamp must be tz-aware.")
    ts_ny = ts.dt.tz_convert("America/New_York")

    features = pd.DataFrame(index=df.index)
    features["hour_of_day"] = ts_ny.dt.hour
    features["minute_of_hour"] = ts_ny.dt.minute
    features["day_of_week"] = ts_ny.dt.dayofweek
    features["is_monday"] = (features["day_of_week"] == 0).astype(int)
    features["is_friday"] = (features["day_of_week"] == 4).astype(int)
    features["is_morning_session"] = (
        (features["hour_of_day"] < 12)
        & ~((features["hour_of_day"] == 9) & (features["minute_of_hour"] < 30))
    ).astype(int)
    features["is_afternoon_session"] = (
        ((features["hour_of_day"] == 13) & (features["minute_of_hour"] >= 30))
        | (features["hour_of_day"] == 14)
        | ((features["hour_of_day"] == 15) & (features["minute_of_hour"] < 30))
    ).astype(int)
    features["direction_long"] = (df["direction"] == "long").astype(int)
    features["quantity"] = df["quantity"].astype(int)
    features["entry_price_round"] = (df["entry_price"] // 5 * 5).astype(float)

    # Proxy: bars since session open (15-min bars only)
    # 09:30 = 0, 09:45 = 1, ... 12:00 = 10 (lunch starts)
    minutes_since_open = (
        (features["hour_of_day"] - 9) * 60
        + features["minute_of_hour"] - 30
    )
    # Clip to non-negative (premarket signals would be 0 anyway)
    features["minutes_since_open"] = minutes_since_open.clip(lower=0)

    return features


def build_targets(trades_df: pd.DataFrame) -> pd.Series:
    """Build the binary target: 1 = winning trade, 0 = losing or scratch.

    We exclude scratches (PnL == 0) by default since they're not informative
    for failure analysis. Caller can override.
    """
    return (trades_df["net_pnl_usd"] > 0).astype(int).rename("is_winner")


# ---------------------------------------------------------------------------
# Decision tree analysis
# ---------------------------------------------------------------------------

@dataclass
class TreeAnalysisResult:
    """Output of fit_decision_tree with evaluation and interpretation."""
    train_accuracy: float
    test_accuracy: float
    baseline_accuracy: float        # = accuracy if we always predict majority class
    n_train: int
    n_test: int
    feature_importances: pd.Series   # indexed by feature name, sorted desc
    tree_rules: str                  # sklearn export_text output
    confusion_matrix_test: np.ndarray
    model: DecisionTreeClassifier

    @property
    def learned_anything(self) -> bool:
        """True if the model beats baseline on test set by at least 3%."""
        return self.test_accuracy > self.baseline_accuracy + 0.03

    def summary(self) -> str:
        verdict = "LEARNED patterns" if self.learned_anything else "no clear pattern found"
        lines = [
            "Decision tree analysis",
            f"  Train acc    : {self.train_accuracy:.3f} (N={self.n_train})",
            f"  Test acc     : {self.test_accuracy:.3f} (N={self.n_test})",
            f"  Baseline acc : {self.baseline_accuracy:.3f} (always-majority)",
            f"  Verdict      : {verdict}",
            "",
            "  Top feature importances:",
        ]
        for name, imp in self.feature_importances.head(5).items():
            lines.append(f"    {name:30s} : {imp:.3f}")
        return "\n".join(lines)


def fit_decision_tree(
    features: pd.DataFrame,
    targets: pd.Series,
    test_size: float = 0.3,
    max_depth: int = 4,
    min_samples_leaf: int = 5,
    random_state: int = 42,
) -> TreeAnalysisResult:
    """Fit a decision tree and evaluate on a held-out split.

    Args:
        features: DataFrame of per-trade features.
        targets: binary Series (1 = winner).
        test_size: fraction of data held out for evaluation.
        max_depth: tree depth cap (prevents overfit on small samples).
        min_samples_leaf: minimum trades per leaf (stability).
        random_state: for reproducible splits.

    Returns:
        TreeAnalysisResult.
    """
    if len(features) != len(targets):
        raise ValueError(
            f"features and targets length mismatch: "
            f"{len(features)} vs {len(targets)}"
        )
    if len(features) < 10:
        raise ValueError(
            f"Need at least 10 trades for a sensible split; got {len(features)}."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        features, targets,
        test_size=test_size, random_state=random_state,
        stratify=targets if targets.nunique() > 1 else None,
    )

    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    tree.fit(X_train, y_train)

    train_pred = tree.predict(X_train)
    test_pred = tree.predict(X_test)
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    # Baseline: always predict the majority class of the training set
    majority = y_train.mode().iloc[0]
    baseline_acc = accuracy_score(y_test, np.full_like(y_test, majority))

    importances = pd.Series(
        tree.feature_importances_,
        index=features.columns,
    ).sort_values(ascending=False)

    rules = export_text(tree, feature_names=list(features.columns))
    cm = confusion_matrix(y_test, test_pred)

    return TreeAnalysisResult(
        train_accuracy=train_acc,
        test_accuracy=test_acc,
        baseline_accuracy=baseline_acc,
        n_train=len(X_train),
        n_test=len(X_test),
        feature_importances=importances,
        tree_rules=rules,
        confusion_matrix_test=cm,
        model=tree,
    )


# ---------------------------------------------------------------------------
# SHAP analysis
# ---------------------------------------------------------------------------

@dataclass
class ShapAnalysisResult:
    """Output of shap_analysis — global feature importance from SHAP."""
    mean_abs_shap: pd.Series         # global importance per feature
    shap_values: np.ndarray          # (n_samples, n_features) for positive class
    base_value: float                # model's expected output without features
    feature_names: List[str]
    n_samples: int

    def summary(self) -> str:
        lines = [
            "SHAP analysis",
            f"  Samples        : {self.n_samples}",
            f"  Base value     : {self.base_value:.3f}",
            "",
            "  Top features by mean |SHAP|:",
        ]
        for name, val in self.mean_abs_shap.head(5).items():
            lines.append(f"    {name:30s} : {val:.4f}")
        return "\n".join(lines)


def shap_analysis(
    model: DecisionTreeClassifier,
    features: pd.DataFrame,
) -> ShapAnalysisResult:
    """Compute SHAP values for a fitted tree model.

    Imports shap lazily because it's heavy. Uses TreeExplainer, which is
    fast and exact for tree-based models.

    Args:
        model: a fitted DecisionTreeClassifier (or any tree-based sklearn model).
        features: the feature DataFrame on which to compute SHAP values.

    Returns:
        ShapAnalysisResult.
    """
    try:
        import shap
    except ImportError as e:
        raise ImportError(
            "shap is required for failure_mining.shap_analysis. "
            "Install with: pip install shap"
        ) from e

    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(features)

    # sklearn DecisionTreeClassifier returns a list of 2 arrays (one per class)
    # We take the "winner" class (index 1) for interpretability.
    # Newer versions of shap may return a 3D array (n, d, classes) instead.
    if isinstance(raw, list):
        shap_vals = raw[1]  # positive class
    elif raw.ndim == 3:
        shap_vals = raw[:, :, 1]
    else:
        shap_vals = raw

    mean_abs = pd.Series(
        np.abs(shap_vals).mean(axis=0),
        index=features.columns,
    ).sort_values(ascending=False)

    # expected_value can be a list or a scalar depending on shap version
    base = explainer.expected_value
    if hasattr(base, "__iter__"):
        base = base[1]  # winner class

    return ShapAnalysisResult(
        mean_abs_shap=mean_abs,
        shap_values=shap_vals,
        base_value=float(base),
        feature_names=list(features.columns),
        n_samples=len(features),
    )


# ---------------------------------------------------------------------------
# HDBSCAN clustering on losing trades
# ---------------------------------------------------------------------------

@dataclass
class ClusterAnalysisResult:
    """Output of cluster_losing_trades."""
    cluster_labels: np.ndarray        # -1 = noise, 0+ = cluster id
    n_clusters: int                   # excluding noise
    n_noise: int
    cluster_summary: pd.DataFrame     # per-cluster descriptive stats
    feature_names: List[str]

    def summary(self) -> str:
        lines = [
            "HDBSCAN cluster analysis (losing trades)",
            f"  Losing trades       : {len(self.cluster_labels)}",
            f"  Clusters found      : {self.n_clusters}",
            f"  Noise (unclustered) : {self.n_noise}",
        ]
        if self.n_clusters > 0:
            lines.append("")
            lines.append("  Cluster sizes:")
            sizes = (
                pd.Series(self.cluster_labels)
                .value_counts()
                .sort_index()
            )
            for label, count in sizes.items():
                tag = "noise" if label == -1 else f"cluster {label}"
                lines.append(f"    {tag}: {count}")
        return "\n".join(lines)


def cluster_losing_trades(
    features: pd.DataFrame,
    targets: pd.Series,
    min_cluster_size: int = 5,
    min_samples: Optional[int] = None,
) -> ClusterAnalysisResult:
    """Run HDBSCAN on the feature vectors of LOSING trades only.

    Args:
        features: DataFrame of per-trade features.
        targets: binary Series (1 = winner, 0 = loser/scratch).
        min_cluster_size: minimum trades per cluster.
        min_samples: HDBSCAN tuning parameter; if None, uses HDBSCAN default.

    Returns:
        ClusterAnalysisResult with per-cluster descriptive statistics on the
        original features.
    """
    try:
        import hdbscan
    except ImportError as e:
        raise ImportError(
            "hdbscan is required for failure_mining.cluster_losing_trades. "
            "Install with: pip install hdbscan"
        ) from e

    if len(features) != len(targets):
        raise ValueError("features and targets length mismatch")

    losing_mask = targets == 0
    loser_features = features[losing_mask]

    if len(loser_features) < min_cluster_size * 2:
        warnings.warn(
            f"Only {len(loser_features)} losing trades; clustering may be unreliable. "
            f"Minimum recommended: {min_cluster_size * 2}."
        )

    if len(loser_features) == 0:
        return ClusterAnalysisResult(
            cluster_labels=np.array([], dtype=int),
            n_clusters=0,
            n_noise=0,
            cluster_summary=pd.DataFrame(),
            feature_names=list(features.columns),
        )

    # Standardize features so that HDBSCAN's distance metric is scale-invariant
    X = loser_features.to_numpy(dtype=float)
    # Avoid division by zero when a feature has zero variance
    col_std = X.std(axis=0)
    col_std[col_std == 0] = 1.0
    X_norm = (X - X.mean(axis=0)) / col_std

    clusterer_kwargs = {"min_cluster_size": min_cluster_size}
    if min_samples is not None:
        clusterer_kwargs["min_samples"] = min_samples

    clusterer = hdbscan.HDBSCAN(**clusterer_kwargs)
    labels = clusterer.fit_predict(X_norm)

    unique_clusters = sorted(set(labels) - {-1})
    n_clusters = len(unique_clusters)
    n_noise = int((labels == -1).sum())

    # Build per-cluster descriptive stats on the ORIGINAL features
    summary_rows = []
    for cl in unique_clusters:
        cluster_mask = labels == cl
        sub = loser_features[cluster_mask]
        row = {"cluster": cl, "n_trades": int(cluster_mask.sum())}
        for col in features.columns:
            row[f"{col}_mean"] = float(sub[col].mean())
        summary_rows.append(row)

    cluster_summary = (
        pd.DataFrame(summary_rows).set_index("cluster")
        if summary_rows else pd.DataFrame()
    )

    return ClusterAnalysisResult(
        cluster_labels=labels,
        n_clusters=n_clusters,
        n_noise=n_noise,
        cluster_summary=cluster_summary,
        feature_names=list(features.columns),
    )


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------

@dataclass
class FailureMiningReport:
    """Bundle of all failure-mining outputs for a single strategy."""
    n_trades: int
    n_winners: int
    n_losers: int
    tree_analysis: Optional[TreeAnalysisResult]
    shap_analysis: Optional[ShapAnalysisResult]
    cluster_analysis: Optional[ClusterAnalysisResult]
    features: pd.DataFrame = field(repr=False)
    targets: pd.Series = field(repr=False)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "Failure Mining Report",
            "=" * 60,
            f"  Trades   : {self.n_trades}",
            f"  Winners  : {self.n_winners}",
            f"  Losers   : {self.n_losers}",
            "",
        ]
        if self.tree_analysis is not None:
            lines.append(self.tree_analysis.summary())
            lines.append("")
        if self.shap_analysis is not None:
            lines.append(self.shap_analysis.summary())
            lines.append("")
        if self.cluster_analysis is not None:
            lines.append(self.cluster_analysis.summary())
        return "\n".join(lines)


def run_failure_mining(
    trades_df: pd.DataFrame,
    features: Optional[pd.DataFrame] = None,
    skip_shap: bool = False,
    skip_clustering: bool = False,
    random_state: int = 42,
) -> FailureMiningReport:
    """Run the full failure-mining pipeline on a trades DataFrame.

    Args:
        trades_df: DataFrame from BacktestEngine.trades_df().
        features: optional pre-built features. If None, build_default_features
            is called on trades_df.
        skip_shap: skip SHAP analysis (speeds things up; useful if shap
            unavailable or not needed).
        skip_clustering: skip HDBSCAN (useful with very few losses).
        random_state: reproducibility seed.

    Returns:
        FailureMiningReport.
    """
    if trades_df.empty:
        raise ValueError("Cannot run failure mining on empty trade log.")

    if features is None:
        features = build_default_features(trades_df)

    targets = build_targets(trades_df)

    n = len(trades_df)
    n_win = int(targets.sum())
    n_loss = n - n_win

    tree_result = None
    shap_result = None
    cluster_result = None

    # Need at least a minimum of both classes for supervised analysis
    if n_win >= 5 and n_loss >= 5 and n >= 20:
        tree_result = fit_decision_tree(features, targets, random_state=random_state)

        if not skip_shap:
            try:
                shap_result = shap_analysis(tree_result.model, features)
            except ImportError:
                warnings.warn("shap not available; skipping SHAP analysis.")
    else:
        warnings.warn(
            f"Too few samples for tree analysis (N={n}, wins={n_win}, losses={n_loss}). "
            "Skipping."
        )

    if not skip_clustering and n_loss >= 10:
        try:
            cluster_result = cluster_losing_trades(features, targets)
        except ImportError:
            warnings.warn("hdbscan not available; skipping clustering.")

    return FailureMiningReport(
        n_trades=n,
        n_winners=n_win,
        n_losers=n_loss,
        tree_analysis=tree_result,
        shap_analysis=shap_result,
        cluster_analysis=cluster_result,
        features=features,
        targets=targets,
    )
