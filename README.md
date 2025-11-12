(# eLivestock — prediction utilities)

This repository contains utilities to prepare livestock event data, train models, generate predictions from CSV input, and upload prediction results to a MySQL database.

## What this project does
- Loads livestock event records (from a database or CSV)
- Performs feature engineering (ages, event history, farm-level aggregates, simple vaccination recency)
- Builds a scikit-learn ColumnTransformer preprocessor (numeric scaling + OneHotEncoder for categoricals)
- Trains models to predict disease presence and to predict weight
- Exposes scripts to run batch predictions from CSV and upload the resulting CSV into MySQL

## Models used
- Classification (disease presence): XGBoost (XGBClassifier)
- Regression (weight prediction): LightGBM (LGBMRegressor)

These models are trained in `train_models.py` (by default using the configured database source) or in `train_from_csv.py` (train from the sample CSV for local development).

Preprocessing: a scikit-learn `ColumnTransformer` using `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown='ignore')` for categorical features.

Model artifacts (saved with `joblib`) are written to the `models/` directory:
- `preprocessor.joblib` — fitted ColumnTransformer
- `disease_presence_xgb.joblib` — trained XGBoost classifier
- `weight_reg.joblib` — trained LightGBM regressor

## Quick setup
1. Create and activate a Python virtual environment (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Configure database credentials in `config.py` (DB dictionary).

## Training

Train using the database (recommended when DB is available):

```powershell
python train_models.py
```

Or train locally from the sample CSV (faster during development):

```powershell
python train_from_csv.py sample_livestock_records.csv
```

Both scripts will fit the preprocessor and save the fitted preprocessor and models to `models/`.

## Generate predictions from CSV

Use `predict_csv.py` to create a predictions CSV from an input events CSV. Example:

```powershell
python predict_csv.py sample_livestock_records.csv predictions_output.csv
```

This produces `predictions_output.csv` with these added columns: `pred_disease_label`, `pred_disease_proba`, `pred_weight`.

## Upload predictions to MySQL

There are two options to upload predictions to the database:

- `predict_csv.py` has a `--upload` mode (or the `save_to_db` flag when running predictions) to append predictions to the default predictions table.
- `prediction_uploader.py` exposes a `PredictionUploader` class and a CLI with `--if-exists` control (append/replace/fail).

Example (upload via CLI):

```powershell
python prediction_uploader.py predictions_output.csv --if-exists append
```

By default the code writes to the table name defined in `config.PRED_TABLE_DISEASE` (default: `pred_disease_presence`).

Note: The code will attempt to recreate the predictions table with a schema that contains the following columns: `e_livestock_tag`, `event_date_time`, `farm_id`, `country`, `pred_disease_label`, `pred_disease_proba`, `pred_weight`.

## Files of interest
- `data_prep.py` — feature engineering and preprocessor builder
- `train_models.py` — training pipeline that reads from the DB and saves models
- `train_from_csv.py` — training pipeline that reads from `sample_livestock_records.csv`
- `predict_csv.py` — batch prediction script (CSV -> CSV) and upload helper
- `prediction_uploader.py` — class-based uploader with CLI
- `db_connect.py` — lightweight DB helpers using SQLAlchemy + pandas

## Tips and troubleshooting
- If you see a `NotFittedError` when running predictions, re-run training so a fitted preprocessor is saved to `models/preprocessor.joblib`.
- If there is a "feature shape mismatch" (classifier expected N features, got M), ensure the preprocessor loaded at prediction time is the same fitted transformer used during model training. Re-train both models and preprocessor together if needed.

## License & notes
This is a small internal tool — adapt and extend as needed. No explicit license is included in this repository.

If you want, I can add a small test harness or CI steps to re-run training and check that `preprocessor.joblib` and `disease_presence_xgb.joblib` agree on the feature dimension.

