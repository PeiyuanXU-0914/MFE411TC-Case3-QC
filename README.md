# MFE411TC Case 3 analysis code

This bundle contains the Python workflow and the pinned dependencies for Case 3.

## Run with an authorised local copy of the data

1. Create a Python 3.12 environment and install the dependencies using
   pip install -r requirements.txt.
2. Run python run_all.py --data path/to/Etch.csv.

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
