"""Answer the internship question: how well can demand be predicted over a
window of X days, forecast Y days in advance?

Runs the final (purged chronological) protocol on every category for each
(X, Y) pair, then summarises the selected model against the naive baseline.

    python run_xy_grid.py            # X in {7,14,28}, Y in {1,7,14} (~6 min)
    python run_xy_grid.py --X 7 14 --Y 1 7 --limit 5   # quick test

Reading the output (results/xy_grid_summary.csv):
  * compare the selected model with the baseline for the SAME (X, Y);
  * do NOT compare WAPE across different X: widening X enlarges the WAPE
    denominator, so WAPE falls with X partly by construction;
  * Y is the clean axis: at fixed X, a larger Y is a harder forecast.
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd

from src import config
from src import pipeline as pipe

OUT = Path("results")
MODELS_FILE = OUT / "xy_grid_models.csv"
SUMMARY_FILE = OUT / "xy_grid_summary.csv"


def summarise(grid: pd.DataFrame) -> pd.DataFrame:
    """One row per (X, Y): selected model versus the naive baseline."""
    rows = []
    for (X, Y), g in grid.groupby(["X", "Y"]):
        sel = g[g["selected"]].set_index("Category")["Test WAPE (%)"]
        base = (g[g["Model"].str.contains("Baseline")]
                .set_index("Category")["Test WAPE (%)"]
                .reindex(sel.index))
        d = sel - base
        rows.append({
            "X": X, "Y": Y, "categories": len(sel),
            "test_rows": int(g["n_test"].iloc[0]),
            "selected_median_wape": round(sel.median(), 2),
            "baseline_median_wape": round(base.median(), 2),
            "selected_mean_wape": round(sel.mean(), 2),
            "baseline_mean_wape": round(base.mean(), 2),
            "selected_better": int((d < -1e-9).sum()),
            "equal": int((d.abs() <= 1e-9).sum()),
            "selected_worse": int((d > 1e-9).sum()),
            "selected_under_30pct": int((sel < 30).sum()),
            "baseline_under_30pct": int((base < 30).sum()),
        })
    return pd.DataFrame(rows)


def main(X_list, Y_list, limit):
    warnings.filterwarnings("ignore")
    OUT.mkdir(exist_ok=True)
    daily = pd.read_csv(config.DAILY_CLEAN, parse_dates=["Date"])
    daily = daily[~daily["Category"].isin(config.EXCLUDED_CATEGORIES)]
    categories = sorted(daily["Category"].unique())[:limit]

    done = pd.read_csv(MODELS_FILE) if MODELS_FILE.exists() else pd.DataFrame()
    frames = [done] if not done.empty else []
    finished = (set(zip(done["X"], done["Y"])) if not done.empty else set())

    for X in X_list:
        for Y in Y_list:
            if (X, Y) in finished:
                print(f"X={X} Y={Y}: already done, skipped")
                continue
            parts = []
            for category in categories:
                r = pipe.run_pipeline(daily, category, X=X, Y=Y, verbose=False,
                                      split_strategy="purged_chronological")
                if r is None:
                    continue
                res = r["results"].copy()
                res["selected"] = res["Model"] == r["best_model"]
                res["n_train"] = len(r["splits"]["train"])
                res["n_val"] = len(r["splits"]["validation"])
                res["n_test"] = len(r["splits"]["test"])
                parts.append(res)
            frames.append(pd.concat(parts))
            pd.concat(frames).to_csv(MODELS_FILE, index=False)
            print(f"X={X} Y={Y}: done", flush=True)

    grid = pd.concat(frames)
    summary = summarise(grid)
    summary.to_csv(SUMMARY_FILE, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--X", type=int, nargs="+", default=[7, 14, 28])
    p.add_argument("--Y", type=int, nargs="+", default=[1, 7, 14])
    p.add_argument("--limit", type=int, default=None,
                   help="Only the first N categories (quick test).")
    a = p.parse_args()
    main(a.X, a.Y, a.limit)
