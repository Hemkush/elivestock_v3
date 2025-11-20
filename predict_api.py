# predict_api.py

from fastapi import FastAPI, UploadFile, File, Form
import shutil
import os
import uvicorn
import pandas as pd
from predict_csv import validate_and_prepare_input
import joblib
import config
from db_connect import read_table, write_df_to_table

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def predict_from_df(df, output_csv=None, save_to_db=False, db_table=config.PREDICTION_TABLE):
    # Load models
    preprocessor = joblib.load(os.path.join(config.MODEL_DIR, "preprocessor_fitted.joblib"))
    clf = joblib.load(os.path.join(config.MODEL_DIR, "disease_presence_xgb.joblib"))
    reg = joblib.load(os.path.join(config.MODEL_DIR, "weight_reg.joblib"))

    df = validate_and_prepare_input(df)
    numeric_features = ['age_at_event_days','days_since_last_vaccination','past_event_count_by_tag','weight','latitude','longitude','farm_event_count','farm_disease_rate','farm_avg_weight']
    categorical_features = ['sex','species','event_type','dip_chemical','dip_type','last_event_type','country']
    feature_cols = numeric_features + categorical_features
    X_raw = df[feature_cols]
    X = preprocessor.transform(X_raw)
    pred_label = clf.predict(X)
    pred_prob = clf.predict_proba(X)[:, 1]
    pred_weight = reg.predict(X)
    out = df.copy()
    out['pred_disease_label'] = pred_label
    out['pred_disease_proba'] = pred_prob
    out['pred_weight'] = pred_weight
    if output_csv:
        out.to_csv(output_csv, index=False)
    if save_to_db:
        write_cols = ['e_livestock_tag','event_date_time','farm_id','herd_name','country','pred_disease_label','pred_disease_proba','pred_weight']
        write_df = out[write_cols].copy()
        write_df_to_table(write_df, db_table, if_exists='append')
    return out

@app.post("/predict/upload-csv/")
async def upload_csv(file: UploadFile = File(...), save_to_db: bool = Form(False)):
    filename = os.path.join(UPLOAD_DIR, file.filename)
    with open(filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    df = pd.read_csv(filename)
    out = predict_from_df(df, output_csv=f"pred_out_{file.filename}", save_to_db=save_to_db)
    return {"status":"success", "output_csv": f"pred_out_{file.filename}", "rows": len(out)}

@app.post("/predict/from-db/")
async def predict_from_db():
    # Fetch all data from livestock_data_v3
    df = read_table(config.SOURCE_TABLE)
    # Run prediction and save to prediction_results table
    out = predict_from_df(df, output_csv=None, save_to_db=True, db_table=config.PREDICTION_TABLE)
    return {"status": "success", "rows": len(out), "db_table": config.PREDICTION_TABLE}

if __name__ == "__main__":
    uvicorn.run("predict_api:app", host="0.0.0.0", port=8000, reload=True)
