# MFE411TC Case 3 analysis code

This bundle contains the Python workflow and the pinned dependencies for Case 3.

## Run with an authorised local copy of the data

1. Create a Python 3.12 environment and install the dependencies using
   pip install -r requirements.txt.
2. Run python run_all.py --data path/to/Etch.csv.

## Experimental scope

Use the five `qc_*.csv` files from **stage 06** to reproduce the model
comparisons, inspection budgets and SHAP results in the report. Both
stratified five-fold validation and leave-one-machine-out validation start
with the same 89 inputs before encoding. They exclude `EQP_ID` from scoring
and retain `Chamber ID`. Figures 1 and 2 use the data in Tables I and II,
respectively.

- **Stages 01-02** audit and clean the data.
- **Stages 03-05** run supplementary experiments. In stage 04, the full
  feature set includes `EQP_ID` in stratified validation (`Full 90`) and
  excludes it when a machine is held out (`Full 89`). These counts refer
  to input columns before one-hot encoding.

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

Treat the inspection budgets as offline assumptions. The folds are not actual
shift queues. Follow the module's data conditions when obtaining the dataset
and handling generated results. The code does not download the dataset.
