# Ferroptosis QSAR

Run from the repository root (`ferroptosis_features.csv` is in the root; outputs go to `saved_models/` and `fp_analysis/`):

1. `python train_model.py`   curation, Butina cluster split, RF/XGBoost/ensemble, evaluation, robustness analyses, SHAP
2. `python fg_enrichment.py` atom environments and functional-group enrichment of Morgan bits (SMARTS strings are set at the top)
3. `python make_figures.py`  Figures 2, 3, 4, 5b, 8b -> `saved_models/figures/`

`external_validation/`: literature consistency check. `cd external_validation; python overlap_check.py`; predictions with `python predict.py --smiles_file <file>`.
`chembl_screening/`: `cd chembl_screening; python filter_inhibitor.py; python score_chembl.py`.

Models are in `saved_models/*_model_pipeline.pkl` (imputation is part of the pipeline). Apply `np.where(np.isinf(x), np.nan, x)` to raw features before `predict_proba`; `predict.py` does this. Package versions are in `requirements.txt`.
