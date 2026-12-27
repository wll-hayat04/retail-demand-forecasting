"""Application adapter. The original research code and results remain unchanged."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASELINE = "7-Day Rolling Sum Baseline"
SCALED_BASELINE = "Horizon-Scaled 7-Day Baseline"
CORE_MODELS = [BASELINE, "Linear Regression", "Random Forest", "XGBoost"]
def read_result(filename):
    return pd.read_csv(RESULTS / filename)

def final_results():
    d = read_result("purged_chronological_54_models.csv")
    return d[d["split_strategy"].eq("purged_chronological")].copy()

def selected_results(d):
    flag = d["selected_on_validation"].astype(str).str.lower().eq("true")
    return d[flag].copy()

def load_daily(source):
    """Daily data only, not raw transactions. Reject incomplete calendars."""
    d = pd.read_csv(source)
    d.columns = d.columns.str.strip()
    needed = ["Date", "Category", "Quantity"]
    if not set(needed).issubset(d.columns):
        raise ValueError("CSV must contain Date, Category and Quantity columns.")
    d = d[needed].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="raise").dt.normalize()
    d["Quantity"] = pd.to_numeric(d["Quantity"], errors="raise")
    if d.empty or d.isna().any().any() or not np.isfinite(d.Quantity).all():
        raise ValueError("The data must be nonempty, complete and finite.")
    d["Category"] = d.Category.astype(str).str.strip()
    if (d.Category == "").any() or (d.Quantity < 0).any():
        raise ValueError("Category names cannot be blank; quantity must be nonnegative.")
    if d.duplicated(["Date", "Category"]).any():
        raise ValueError("Duplicate date/category pairs. Aggregate transactions first.")
    d = d.sort_values(["Category", "Date"]).reset_index(drop=True)
    gaps = d.groupby("Category").Date.diff().dropna()
    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Incomplete daily calendar. Explicitly include zero-sales days (do not replace unknown data with zero).")
    return d

def historical_backtest(daily, category, X, Y, model_names):
    """Call the original feature engineering, chronological purge and model registry."""
    from src import config, features, splits, pipeline
    from src.metrics import metrics_row
    frame = features.build_features(daily, category, X=X, Y=Y)
    if len(frame) < 50:
        raise ValueError("Fewer than 50 usable labeled rows after target/lag construction.")
    target = config.target_name(X, Y)
    inputs = features.available_features(frame)
    parts = splits.purged_chronological_split(frame, X=X, Y=Y)
    if min(len(v) for v in parts.values()) < 2:
        raise ValueError("Insufficient observations after purging train/validation/test boundaries. Use more history or shorter horizons.")
    names = [SCALED_BASELINE if n == BASELINE and X != 7 else n for n in model_names]
    ordinary = [n for n in names if n != SCALED_BASELINE]
    scores, preds = pipeline.train_all_models(parts, inputs, target, only=ordinary)
    # The source archive references this helper but lacks its implementation.
    # Implement it locally: seven-day observed sum scaled to X days.
    if SCALED_BASELINE in names:
        train, val, test = (parts[k] for k in ["train", "validation", "test"])
        tr, va, te = [p["rolling_sum_7"].to_numpy() * X / 7 for p in (train, val, test)]
        row = metrics_row(train[target], tr, val[target], va, test[target], te, Model=SCALED_BASELINE)
        scores = pd.concat([scores, pd.DataFrame([row])], ignore_index=True)
        preds[SCALED_BASELINE] = {"validation": va, "test": te}
    if scores.empty or not np.isfinite(scores["Validation WAPE (%)"]).any():
        raise ValueError("No model with a defined validation WAPE. Check that validation demand is nonzero.")
    winner = scores.loc[scores["Validation WAPE (%)"].idxmin(), "Model"]
    overlap = splits.split_overlap_report(parts, X)
    # Original purged split is chronological; preserve prediction/date alignment.
    test = parts["test"].copy()
    curves = pd.DataFrame({"Reference date": test.Date.to_numpy(), "Actual": test[target].to_numpy()})
    for name, p in preds.items():
        curves[name] = np.maximum(p["test"], 0)
    curves = curves.sort_values("Reference date")
    return scores, curves, overlap, winner, [n for n in names if n not in preds]

def future_forecast(daily, category, X, Y, model_name):
    """Refit a chosen existing model on all observed labels; predict one unknown target.
    Padding is used ONLY to compute the next origin's past-only features. Padded labels
    are never used in fit or reported as actual observations.
    """
    from src import config, features, models
    history = daily[daily.Category.eq(category)][["Date", "Category", "Quantity"]].copy()
    end = history.Date.max()
    origin = end + pd.Timedelta(days=1)
    train = features.build_features(history, category, X=X, Y=Y)
    if len(train) < 50:
        raise ValueError("Not enough fully observed examples for refitting.")
    pad = pd.DataFrame({"Date": pd.date_range(origin, periods=X+Y), "Category": category, "Quantity": 0.0})
    extended = pd.concat([history, pad], ignore_index=True)
    row = features.build_features(extended, category, X=X, Y=Y)
    row = row[row.Date.eq(origin)]
    if len(row) != 1:
        raise ValueError("Unable to construct the future reference row.")
    target = config.target_name(X, Y)
    inputs = features.available_features(train)
    # Drop the placeholder target before calling the forecast method; existing
    # baseline / regression / tree methods use only the date and input features.
    row = row.drop(columns=[target])
    name = SCALED_BASELINE if model_name == BASELINE and X != 7 else model_name
    if name == SCALED_BASELINE:
        p = row["rolling_sum_7"].to_numpy() * X / 7
    else:
        _, _, p = models.MODELS[name](train, row, row, inputs, target)
    pred = float(np.maximum(p[0], 0))
    if not np.isfinite(pred):
        raise ValueError("The model returned a non-finite forecast.")
    return {"model": name, "origin": origin, "start": origin + pd.Timedelta(days=Y),
            "end": origin + pd.Timedelta(days=Y+X-1), "units": pred,
            "training_rows": len(train), "last_observed": end}
