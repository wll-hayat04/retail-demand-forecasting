import numpy as np
import pandas as pd
import pytest

from src import config, pipeline as pipe
from src.features import build_features
from src.metrics import evaluate_forecast, metrics_row


def make_daily(n_days=374, category="Test Category", seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    qty = 100 + 30 * np.sin(2 * np.pi * t / 7) + rng.poisson(20, n_days)
    return pd.DataFrame({
        "Date": pd.date_range("2010-12-01", periods=n_days, freq="D"),
        "Category": category,
        "Quantity": qty.astype(float),
    })


def test_nan_predictions_give_nan_metrics_instead_of_crashing():
    y = np.arange(1.0, 11.0)
    row = metrics_row(y, np.full(10, np.nan), y, y, y, y, Model="TabFM")
    assert np.isnan(row["Train WAPE (%)"])
    assert row["Validation WAPE (%)"] == 0
    assert evaluate_forecast(y, np.full(10, np.nan))["wape"] != 0  # NaN


def test_feature_scores_returns_sorted_scores_for_every_feature():
    daily = make_daily()
    data = build_features(daily, "Test Category", X=7, Y=7)
    features = [c for c in config.FEATURES if c in data.columns]
    target = config.target_name(7, 7)

    scores = pipe.feature_scores(data, features, target)

    assert set(scores.index) == set(features)
    assert scores.is_monotonic_decreasing
    assert (scores >= 0).all()
    assert pipe.select_features(data, features, target, 5) == list(scores.index[:5])


def test_default_split_is_the_configured_one_and_rows_are_labelled():
    res = pipe.run_pipeline(make_daily(), "Test Category", verbose=False)

    assert res["split_strategy"] == config.DEFAULT_SPLIT
    rows = res["results"]
    assert (rows["split_strategy"] == config.DEFAULT_SPLIT).all()
    assert rows["split_label"].str.contains("overlap").all()
    if config.DEFAULT_SPLIT == "random_standard":
        assert rows["split_label"].str.contains("optimistic").all()
        assert (rows["test_overlap_with_train_pct"] > 90).all()


def test_purged_split_rows_are_labelled_without_leakage():
    res = pipe.run_pipeline(make_daily(), "Test Category", verbose=False,
                            split_strategy="purged_chronological")

    rows = res["results"]
    assert (rows["test_overlap_with_train_pct"] == 0).all()
    assert rows["split_label"].str.contains("no leakage").all()
    assert (res["split_overlap_report"]["Overlapping rows (%)"] == 0).all()


def test_exploratory_splits_warn():
    daily = make_daily()
    with pytest.warns(UserWarning, match="exploratory"):
        res = pipe.run_pipeline(daily, "Test Category", verbose=False,
                                stratified=True)
    assert res["split_strategy"] == "stratified_block"


def test_optimize_horizons_keeps_x_fixed_and_searches_y_on_purged_split():
    daily = make_daily()
    best_X, best_Y, x_table, y_table = pipe.optimize_horizons(
        daily, "Test Category", Y_range=range(1, 8)
    )
    assert best_X == config.DEFAULT_X
    assert x_table.empty
    assert best_Y in range(1, 8)
    assert y_table["val_wape"].notna().all()


def test_random_split_is_a_partition_and_leaks_while_purged_does_not():
    from src import splits as spl
    data = build_features(make_daily(), "Test Category", X=7, Y=7)

    rnd = spl.random_split(data)
    sizes = [len(rnd[k]) for k in ("train", "validation", "test")]
    assert sum(sizes) == len(data)
    dates = [set(rnd[k]["Date"]) for k in ("train", "validation", "test")]
    assert not (dates[0] & dates[1]) and not (dates[0] & dates[2])

    leak_rnd = spl.target_window_overlap_ratio(rnd["test"], rnd["train"], X=7)
    assert leak_rnd > 0.9

    pur = spl.purged_chronological_split(data, X=7, Y=7)
    assert spl.target_window_overlap_ratio(pur["test"], pur["train"], X=7) == 0


def test_random_standard_strategy_runs_with_label():
    res = pipe.run_pipeline(make_daily(), "Test Category", verbose=False,
                            split_strategy="random_standard")
    assert res["split_strategy"] == "random_standard"
    assert res["results"]["split_label"].str.startswith("Standard random").all()
