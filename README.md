# MFE411TC Case 3 analysis code

This bundle contains the Python workflow and the pinned dependencies for Case 3.

## Run with an authorised local copy of the data

1. Create a Python 3.12 environment and install the dependencies using
   pip install -r requirements.txt.
2. Run python run_all.py --data path/to/Etch.csv.
3. View outputs/tables/qc_transfer_no_equipment_id.csv and
   outputs/tables/qc_matched_inspection_budget.csv. The first fixes the model
   inputs across validation protocols and reports each held-out machine. The
   second compares methods at equal offline inspection budgets.
4. Review outputs/tables/qc_matched_lightgbm_shap.csv for the explanation of the
   fitted LightGBM pipelines. The score and its SHAP explanation use the same
   fitted preprocessing and fold model.

Treat the inspection budgets as offline assumptions. The folds are not actual
shift queues. Follow the module's data conditions when obtaining the dataset
and handling generated results. The code does not download the dataset.
