
# eLivestock — Automated Prediction API & Utilities

This project automates livestock event prediction using trained machine learning models, with a FastAPI service for batch and database-driven predictions. Results are saved directly to your MySQL database.

## Project Workflow

1. **Data Source**: Livestock event records are stored in the MySQL table `livestock_data_v3`.
2. **API Trigger**: When the `/predict/from-db/` API endpoint is called, the service:
	- Fetches all records from `livestock_data_v3`.
	- Runs feature engineering and prediction using trained models.
	- Saves new prediction results to the `prediction_results` table in the database.
3. **Alternative Flow**: You can also upload a CSV via `/predict/upload-csv/` to run predictions and optionally save results to the DB.

## Models Used
- **Classification (disease presence):** XGBoost (`XGBClassifier`)
- **Regression (weight prediction):** LightGBM (`LGBMRegressor`)

Preprocessing uses a scikit-learn `ColumnTransformer` (`StandardScaler` for numeric, `OneHotEncoder` for categoricals).

Artifacts are saved in the `models/` directory:
- `preprocessor.joblib` — fitted preprocessor
- `disease_presence_xgb.joblib` — trained classifier
- `weight_reg.joblib` — trained regressor

## API Usage

Start the API server:
```powershell
python predict_api.py
```

### Automated DB Prediction Endpoint
Fetches all data from the source table, runs predictions, and saves results:
```
POST http://localhost:8000/predict/from-db/
```
Response: `{ "status": "success", "rows": <count>, "db_table": "prediction_results" }`

### CSV Upload Endpoint
Upload a CSV file and run predictions:
```
POST http://localhost:8000/predict/upload-csv/
```
Form fields:
- `file`: CSV file
- `save_to_db`: (optional) `true` to save results to DB

## Manual Prediction & Training

You can still use the CLI scripts for training and batch prediction:

**Train models from DB:**
```powershell
python train_models.py
```

**Train from sample CSV:**
```powershell
python train_from_csv.py sample_livestock_records.csv
```

**Batch predict from CSV:**
```powershell
python predict_csv.py sample_livestock_records.csv predictions_output.csv True
```

**Upload predictions to DB:**
```powershell
python prediction_uploader.py predictions_output.csv --if-exists append
```

## Database Tables
- **Source Table:** `livestock_data_v3`
- **Prediction Results Table:** `prediction_results`

Prediction results include columns:
- `e_livestock_tag`, `event_date_time`, `farm_id`, `herd_name`, `country`, `pred_disease_label`, `pred_disease_proba`, `pred_weight`

## Files of Interest
- `predict_api.py` — FastAPI service, automated endpoints
- `predict_csv.py` — batch prediction logic
- `train_models.py`, `train_from_csv.py` — model training
- `prediction_uploader.py` — class-based uploader
- `db_connect.py` — DB helpers
- `data_prep.py` — feature engineering

## Troubleshooting
- If you see a `NotFittedError`, re-run training to save a fitted preprocessor.
- For feature shape mismatches, retrain both models and preprocessor together.

## License & Notes
This is an internal tool. Adapt as needed. No explicit license included.

