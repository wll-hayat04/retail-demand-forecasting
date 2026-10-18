"""Same pipeline, same models, same features: only the split changes.

Compares, over every category at X = Y = 7:
  * random_standard      - the standard random split requested by the
                           supervisor (optimistic: target windows overlap);
  * purged_chronological - train on the past, test on the future, with
                           overlapping rows purged (no overlap).

The split is NOT chosen from these scores. The standard split is the
reference imposed by the supervisor; the purged one is shown next to it
because it is the only one without target-window overlap.

    python run_split_comparison.py            # all categories (~1.5 min)
    python run_split_comparison.py --limit 5  # quick test
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd

from src import config
from src import pipeline as pipe

X = Y = 7
OUT = Path("results")
MODELS_FILE = OUT / "split_comparison_final_models.csv"
SUMMARY_FILE = OUT / "split_comparison_final_summary.csv"
LABELS = {
    "random_standard": "Standard random split (optimistic)",
    "purged_chronological": "Purged chronological split (no leakage)",
}


def summarise(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, g in grid.groupby("split_strategy", sort=False):
        sel = g[g["selected"]].set_index("Category")
        base = (g[g["Model"].str.contains("Baseline")]
                .set_index("Category").reindex(sel.index))
        d = sel["Test WAPE (%)"] - base["Test WAPE (%)"]
        row = {
            "split": LABELS[strategy],
            "split_strategy": strategy,
            "categories": len(sel),
            "test_rows_overlapping_train_pct":
                round(sel["test_overlap_with_train_pct"].mean(), 1),
            "selected_median_wape": round(sel["Test WAPE (%)"].median(), 2),
            "selected_mean_wape": round(sel["Test WAPE (%)"].mean(), 2),
            "baseline_median_wape": round(base["Test WAPE (%)"].median(), 2),
            "baseline_mean_wape": round(base["Test WAPE (%)"].mean(), 2),
            "selected_positive_r2": int((sel["Test R2"] > 0).sum()),
            "selected_better_than_baseline": int((d < -1e-9).sum()),
            "equal": int((d.abs() <= 1e-9).sum()),
            "selected_worse_than_baseline": int((d > 1e-9).sum()),
        }
        for model, m in g.groupby("Model"):
            row[f"median_wape_{model}"] = round(m["Test WAPE (%)"].median(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def main(limit):
    warnings.filterwarnings("ignore")
    OUT.mkdir(exist_ok=True)
    daily = pd.read_csv(config.DAILY_CLEAN, parse_dates=["Date"])
    daily = daily[~daily["Category"].isin(config.EXCLUDED_CATEGORIES)]
    categories = sorted(daily["Category"].unique())[:limit]

    parts = []
    for strategy in LABELS:
        for category in categories:
            r = pipe.run_pipeline(daily, category, X=X, Y=Y, verbose=False,
                                  split_strategy=strategy)
            rep = r["split_overlap_report"]
            test_vs_train = float(rep[(rep["Split"] == "test")
                                      & (rep["Compared with"] == "train")]
                                  ["Overlapping rows (%)"].iloc[0])
            res = r["results"].copy()
            res["split_strategy"] = strategy
            res["selected"] = res["Model"] == r["best_model"]
            res["test_overlap_with_train_pct"] = test_vs_train
            res["n_train"] = len(r["splits"]["train"])
            res["n_val"] = len(r["splits"]["validation"])
            res["n_test"] = len(r["splits"]["test"])
            parts.append(res)
        print(f"{strategy}: done", flush=True)

    grid = pd.concat(parts, ignore_index=True)
    grid.to_csv(MODELS_FILE, index=False)
    summary = summarise(grid)
    summary.to_csv(SUMMARY_FILE, index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    main(ap.parse_args().limit)
