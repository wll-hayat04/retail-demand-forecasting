# Legacy experiment scripts

One-off scripts written while the single exploratory notebook was being turned
into the modular pipeline in `src/`. They are kept for traceability only.

**Protocol: legacy.** Most of them use block-shuffled or demand-stratified
splits (target windows overlap across partitions; the stratified split also
uses the target), so their numbers are optimistic. Do not quote them as final
results. The leak-free evidence comes from `run_purged_54.py`,
`run_split_comparison.py` and `run_xy_grid.py` at the repository root.

Run from the repository root, with the package installed (`pip install -e .`)
or `PYTHONPATH=.`:

```bash
PYTHONPATH=. python experiments/legacy/13_summary.py
```

| Scripts | Purpose |
|---|---|
| `00_migration_check`, `01_val_vs_test` | check the refactored pipeline against the notebook; validation vs test |
| `02_repeated_splits`, `05_stratified`, `06_split_comparison`, `07_paired_stratified`, `10_check_corrections` | repeated and stratified block splits, split comparison |
| `03_peak_coverage`, `04_wape_denominator` | high-demand coverage; WAPE denominator effect |
| `08_tabfm_test`, `08b_tabfm_minimal`, `11_tabfm_comparison` | TabFM trials and paired comparison |
| `09_final_table`, `12_all_categories`, `13_summary`, `14_selection_loss`, `15_loss_summary`, `16_fixed_vs_selected` | per-category tables and selection-versus-fixed-model summaries (legacy protocol) |
