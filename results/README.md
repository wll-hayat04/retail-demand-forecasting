# Results files

| File | Protocol | Status |
|---|---|---|
| `purged_chronological_54_models.csv`, `purged_chronological_54_splits.csv` | purged chronological, X = Y = 7, 54 categories | **final, leak-free** (`run_purged_54.py`) |
| `split_comparison_final_models.csv`, `split_comparison_final_summary.csv` | standard random vs purged, same models, X = Y = 7 | **final** (`run_split_comparison.py`) |
| `xy_grid_models.csv`, `xy_grid_summary.csv` | purged chronological, X in {7,14,28}, Y in {1,7,14} | **final** (`run_xy_grid.py`) |
| `cancellation_matching_audit.csv` | data cleaning audit | valid (`scripts/audit_cancellations.py`) |
| `split_comparison_raw.csv`, `split_strategy_comparison.csv` | four split strategies, fixed Random Forest | descriptive, from `03_split_strategy.ipynb`; read as a leakage diagnostic, not as a way to choose the split |
| `modeling_repeated_raw.csv` | block splits, 30 seeds | legacy (`02_modeling.ipynb`) |
| `pipeline_results_all_categories.csv`, `strategy_comparison.csv` | stratified block split | legacy (`pipeline.ipynb`, `experiments/legacy`) |
| `repeated_splits_*.csv`, `repeated_stratified_*.csv`, `step9_val_vs_test.csv`, `final_table_revised.csv` | block / stratified splits | legacy (`experiments/legacy`) |
| `tabfm_*.csv` | demand-stratified splits, five categories | legacy exploratory (`04_tabfm.ipynb`) |

Every row produced by `run_pipeline` carries `split_label` and
`test_overlap_with_train_pct`: a standard-split score is labelled optimistic.
