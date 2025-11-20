# predict_csv.py
import pandas as pd
import joblib
import config
import os
from db_connect import write_df_to_table, get_engine
from data_prep import build_preprocessor, parse_dates, add_features

MODEL_DIR = config.MODEL_DIR

def load_pipeline():
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    clf = joblib.load(os.path.join(MODEL_DIR, "disease_presence_xgb.joblib"))
    reg = joblib.load(os.path.join(MODEL_DIR, "weight_reg.joblib"))
    return preprocessor, clf, reg

def validate_and_prepare_input(df_input):
    # Ensure required columns exist and types match
    required = ['birth_date_time','sex','species','farm_id','herd_name','event_date_time','event_type','latitude','longitude','dip_chemical','dip_type','health_event_description','disease','weight','death_type','death_date_time','country','e_livestock_tag']
    missing = [c for c in required if c not in df_input.columns]
    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    df = df_input.copy()
    df = parse_dates(df)
    df = add_features(df)
    return df

def predict_from_csv(csv_path, output_csv="predictions_output.csv", save_to_db=False, db_table=config.PRED_TABLE_DISEASE):
    df_in = pd.read_csv(csv_path)
    df = validate_and_prepare_input(df_in)

    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor_fitted.joblib"))
    clf = joblib.load(os.path.join(MODEL_DIR, "disease_presence_xgb.joblib"))
    reg = joblib.load(os.path.join(MODEL_DIR, "weight_reg.joblib"))

    # Prepare feature matrix (use same feature list as training)
    # Load numeric & categorical feature lists from preprocessor (we saved those names in training)
    # For simplicity we assume same features as in data_prep.build_preprocessor()
    numeric_features = ['age_at_event_days','days_since_last_vaccination','past_event_count_by_tag','weight','latitude','longitude','farm_event_count','farm_disease_rate','farm_avg_weight']
    categorical_features = ['sex','species','event_type','dip_chemical','dip_type','last_event_type','country']
    feature_cols = numeric_features + categorical_features

    X_raw = df[feature_cols]
   
    X = preprocessor.transform(X_raw)

    # Predictions
    pred_label = clf.predict(X)
    pred_prob = clf.predict_proba(X)[:, 1]
    pred_weight = reg.predict(X)

    out = df.copy()
    out['pred_disease_label'] = pred_label
    out['pred_disease_proba'] = pred_prob
    out['pred_weight'] = pred_weight

    out.to_csv(output_csv, index=False)
    print(f"Saved predictions to {output_csv}")

    if save_to_db:
        # choose table and write
        write_cols = ['e_livestock_tag','event_date_time','farm_id','herd_name','country','pred_disease_label','pred_disease_proba','pred_weight']
        write_df = out[write_cols].copy()
        write_df_to_table(write_df, db_table, if_exists='append')
        print(f"Saved predictions to DB table {db_table}")

    return out

if __name__ == "__main__":
    # Example usage:
    import sys
    if len(sys.argv) < 2:
        print("No input CSV provided.", len(sys.argv))
        print("Usage: python predict_csv.py <input_csv> [output_csv] [save_to_db]")
    else:
        csv_path = sys.argv[1]
        print(f"Input CSV: {csv_path}")
        out_csv = sys.argv[2] if len(sys.argv) > 2 else "predictions_output.csv"
        save_db = (len(sys.argv) > 3 and sys.argv[3].lower() in ['true','1','yes'])
        predict_from_csv(csv_path, out_csv, save_db)
