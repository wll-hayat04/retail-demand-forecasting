"""End-to-end forecasting pipeline for one category."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from . import config, features as feat, models as mdl, splits as spl
from .metrics import metrics_row


def feature_scores(train: pd.DataFrame, features: list[str],
                   target: str) -> pd.Series:
    """Mutual information between each feature and the target.

    Returns the scores themselves (sorted, highest first), not just the
    ranking, so the relevance of each variable can be shown and compared.
    Computed on the training split only — ranking on the full dataset would
    leak validation and test information into the feature choice.
    """
    scores = mutual_info_regression(
        train[features], train[target], random_state=config.RANDOM_STATE
    )
    return (pd.Series(scores, index=features, name="mutual_information")
            .sort_values(ascending=False, kind="stable"))


def select_features(train: pd.DataFrame, features: list[str], target: str,
                    n_features: int = 10) -> list[str]:
    """Keep the n features with the highest mutual information (train only)."""
    return list(feature_scores(train, features, target).index[:n_features])


def train_all_models(splits: dict, features: list[str], target: str,
                     only: list[str] | None = None) -> tuple:
    """Run every registered model on one set of splits."""
    train, val, test = splits["train"], splits["validation"], splits["test"]
    names = only if only is not None else mdl.model_names()

    rows, predictions = [], {}
    for name in names:
        fit_predict = mdl.MODELS[name]
        try:
            train_pred, val_pred, test_pred = fit_predict(
                train, val, test, features, target
            )
        except Exception as exc:
            # One model failing must not abort a 54-category run.
            print(f"    [{name}] failed: {type(exc).__name__}: {exc}")
            continue

        rows.append(
            metrics_row(
                train[target], train_pred,
                val[target], val_pred,
                test[target], test_pred,
                Model=name,
            )
        )
        predictions[name] = {"validation": val_pred, "test": test_pred}

    return pd.DataFrame(rows), predictions


def optimize_horizons(daily, category, X_range=None, Y_range=range(1, 15),
                      X_fixed=config.DEFAULT_X):
    """Pick the lead time Y (and optionally the window X) for one category.

    Scored with the 7-day baseline on the validation part of the purged
    chronological split, so the choice is made without target-window overlap.

    Y is the honest quantity to optimise: at fixed X it is a genuine
    difficulty axis. X is NOT searched by default. WAPE is
    ``sum|error| / sum|actual|``; widening X grows the denominator roughly
    linearly while daily errors partly cancel, so WAPE falls with X largely
    by construction. Comparing WAPE across different X compares different
    prediction problems, and X should come from the business replenishment
    cycle. Pass ``X_range`` only to report that sensitivity.

    Returns ``(best_X, best_Y, x_table, y_table)``; ``x_table`` is empty
    when X was not searched.
    """
    from .metrics import evaluate_forecast

    def _val_wape(X, Y):
        data = feat.build_features(daily, category, X=X, Y=Y)
        if len(data) < 50:
            return np.nan
        s = spl.purged_chronological_split(data, X=X, Y=Y)
        if s["validation"].empty:
            return np.nan
        target = config.target_name(X, Y)
        val_pred = mdl.horizon_scaled_baseline(s["validation"], X=X)
        return evaluate_forecast(s["validation"][target], val_pred)["wape"]

    def _argmin(scores, default):
        valid = {k: v for k, v in scores.items() if not np.isnan(v)}
        return min(valid, key=valid.get) if valid else default

    if X_range is None:
        x_scores, best_X = {}, X_fixed
    else:
        x_scores = {X: _val_wape(X, config.DEFAULT_Y) for X in X_range}
        best_X = _argmin(x_scores, X_fixed)

    y_scores = {Y: _val_wape(best_X, Y) for Y in Y_range}
    best_Y = _argmin(y_scores, config.DEFAULT_Y)

    return best_X, best_Y, pd.DataFrame(
        {"X": list(x_scores), "val_wape": list(x_scores.values())}
    ), pd.DataFrame(
        {"Y": list(y_scores), "val_wape": list(y_scores.values())}
    )


def run_pipeline(daily, category, X=config.DEFAULT_X, Y=config.DEFAULT_Y,
                 n_features=None, verbose=True, stratified=None,
                 split_strategy=None) -> dict | None:
    """Full run for one category at fixed X and Y.

    The default split is ``config.DEFAULT_SPLIT`` (the supervisor's standard
    random split). Consecutive targets share X-1 days, so that split leaks
    information and its scores are optimistic: every result row therefore
    carries ``split_label`` and the measured overlap. Always compare with
    ``split_strategy="purged_chronological"``, which has no overlap.
    ``stratified_block`` (uses the target) and ``block_shuffled`` are
    exploratory and emit a warning.
    ``stratified`` is kept for backward compatibility: ``True`` selects
    ``stratified_block`` and ``False`` selects ``block_shuffled``.
    """
    if verbose:
        print(f"\n{'=' * 60}\n{category}  (X={X}, Y={Y})")

    data = feat.build_features(daily, category, X=X, Y=Y)
    if len(data) < 50:
        if verbose:
            print(f"  skipped — only {len(data)} usable rows")
        return None

    target = config.target_name(X, Y)
    features = feat.available_features(data)
    if split_strategy is None:
        if stratified is None:
            split_strategy = config.DEFAULT_SPLIT
        else:
            split_strategy = ("stratified_block" if stratified
                              else "block_shuffled")
    if split_strategy in ("stratified_block", "block_shuffled"):
        warnings.warn(
            f"split_strategy={split_strategy!r} is exploratory: its splits "
            "overlap in target windows (and 'stratified_block' uses the "
            "target). Report it only next to 'purged_chronological'.",
            UserWarning, stacklevel=2,
        )
    if split_strategy == "stratified_block":
        splits = spl.stratified_block_split(data, target)
    elif split_strategy == "block_shuffled":
        splits = spl.block_shuffled_split(data)
    elif split_strategy == "random_standard":
        splits = spl.random_split(data)
    elif split_strategy == "purged_chronological":
        splits = spl.purged_chronological_split(data, X=X, Y=Y,)
    else:
        raise ValueError(
            f"Unknown split_strategy: {split_strategy!r}. "
            "Expected 'purged_chronological', 'random_standard', "
            "'stratified_block' or 'block_shuffled'."
        )

    if n_features is not None:
        features = select_features(splits["train"], features, target,
                                   n_features)

    # Select the baseline appropriate for the forecasting window.
    #
    # X=7: retain the historical baseline used in the reference
    # experiments, avoiding two identical baseline predictions.
    #
    # X!=7: use the horizon-scaled baseline and exclude the
    # historical 7-day baseline from model comparison.

    if X == 7:
        model_names = [
            name
            for name in mdl.model_names()
            if name != "Horizon-Scaled 7-Day Baseline"
        ]
    else:
        model_names = [
            name
            for name in mdl.model_names()
            if name != "7-Day Rolling Sum Baseline"
        ]

    results, predictions = train_all_models(
        splits,
        features,
        target,
        only=model_names,
    )
    results.insert(0, "Category", category)
    results["X"] = X
    results["Y"] = Y

    # Label every row with its split and the overlap measured on it, so a
    # score from an optimistic split is never mistaken for a leak-free one.
    overlap_report = spl.split_overlap_report(splits, X)
    test_vs_train = overlap_report[
        (overlap_report["Split"] == "test")
        & (overlap_report["Compared with"] == "train")
    ]["Overlapping rows (%)"].iloc[0]
    results["split_strategy"] = split_strategy
    results["test_overlap_with_train_pct"] = round(float(test_vs_train), 1)
    results["split_label"] = spl.split_label(split_strategy, test_vs_train)

    # Selected on validation; test is reported but never selected on.
    best = results.loc[results["Validation WAPE (%)"].idxmin()]

    if verbose:
        print(f"  best: {best['Model']}  "
              f"val WAPE {best['Validation WAPE (%)']:.1f}%  "
              f"test WAPE {best['Test WAPE (%)']:.1f}%")

    return {
        "category": category,
        "X": X,
        "Y": Y,
        "features": features,
        "splits": splits,
        "results": results,
        "predictions": predictions,
        "best_model": best["Model"],
        "leakage_ratio": spl.leakage_ratio(splits, X),
        "split_strategy": split_strategy,
        "split_overlap_report": spl.split_overlap_report(splits, X),
    }
