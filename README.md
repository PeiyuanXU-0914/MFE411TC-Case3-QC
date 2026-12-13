# MFE411TC Case 3 analysis code

This bundle contains the Python workflow and the pinned dependencies for Case 3.

## Run with an authorised local copy of the data

1. Create a Python 3.12 environment and run `pip install -r requirements.txt`.
2. From the repository root, run `python run_all.py --data path/to/Etch.csv`.
3. To draw the two report figures, run `python plot_qc_figures.py` after stage 06.

## Experimental scope

Use the five `qc_*.csv` files from **stage 06** to reproduce the model
comparisons, inspection budgets and SHAP results in the report. Random
forest and LightGBM use the same 89 inputs before encoding in both
stratified five-fold and leave-one-machine-out validation. Both exclude
`EQP_ID` from scoring and retain `Chamber ID` as a categorical input.
The stratified budget comparison also includes Ridge and a shallow NG
tree. Each fold's tree uses ten numeric inputs selected by LightGBM SHAP
on the training rows.

- **Stages 01-02** audit and clean the data. The Pearson audit includes
  integer-coded `Chamber ID` among numeric columns. Models that use this
  field apply one-hot encoding within each training split.
- **Stages 03-04** run supplementary comparisons. The full feature set
  includes `EQP_ID` in stratified validation (90 inputs) and excludes it
  when a machine is held out (89 inputs). Counts refer to columns before
  encoding. Pruned models select features within each training split.
- **Stage 05** explores SHAP and candidate NG rules. The report uses the
  held-out SHAP values from stage 06.

## Report tables

The workflow generates these files locally under `outputs/tables/`.

| Report table | File | Contents |
| --- | --- | --- |
| I | `qc_heldout_machine_budget.csv` | Priority review at each unseen machine's 10% cap |
| II | `qc_matched_inspection_budget.csv` | Model results at matched review budgets under stratified validation |
| III | `qc_fold_comparison_k10.csv` | Paired random forest and LightGBM hit counts in the five folds at the main budget |

For Table I, the expected NG count under random selection is the sum of
`Reviewed K * NG / N` across the machine rows for either model.

The same directory contains `qc_transfer_no_equipment_id.csv` with controlled
transfer metrics and `qc_matched_lightgbm_shap.csv` with explanations from the
same fitted fold pipelines used to score the held-out records.

## Report figures

`plot_qc_figures.py` reads the two aggregate tables below and writes PNGs
to `outputs/figures/`. It does not refit models or change the tables.

| Figure | Source | Output |
| --- | --- | --- |
| 1. Held-out machines | Table I | `qc_figure_1_machine.png` |
| 2. Review budgets and NG recall | Table II | `qc_figure_2_budget.png` |

The earlier `fig01_*` and `fig02_*` files are exploratory plots from stage 02.

## Data and interpretation

Treat the inspection budgets as offline assumptions. The folds are not actual
shift queues. Follow the module's data conditions when obtaining the dataset
and handling generated results. The code does not download the dataset.
