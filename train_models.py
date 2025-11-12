# train_models.py
import joblib
import os
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMRegressor
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from data_prep import load_from_db, parse_dates, add_features, build_preprocessor
import config
import pandas as pd
import numpy as np

os.makedirs(config.MODEL_DIR, exist_ok=True)

def train_all(sample_limit=None):
    df = load_from_db(limit=sample_limit)
    df = parse_dates(df)
    df = add_features(df)

    preprocessor, numeric_features, categorical_features = build_preprocessor(save_path=config.MODEL_DIR)

    # Construct X and y for disease_present
    feature_cols = numeric_features + categorical_features
    X_raw = df[feature_cols].copy()
    y = df['disease_present'].astype(int)

    # Fit preprocessor on training data
    preprocessor.fit(X_raw)
    # Save the fitted preprocessor so predictions use the exact same encoding
    

    
    X = preprocessor.transform(X_raw)  # numpy array
    joblib.dump(preprocessor, os.path.join(config.MODEL_DIR, "preprocessor_fitted.joblib"))
    print("[INFO] Saved fitted preprocessor_fitted.joblib")

    # split
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(X, y, df, test_size=0.2, random_state=42, stratify=y)

    # Binary classifier (XGBoost)
    clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=4)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("Disease presence classification report")
    print(classification_report(y_test, preds))
    joblib.dump(clf, f"{config.MODEL_DIR}/disease_presence_xgb.joblib")

    # Weight regressor (LightGBM)
    # We will predict current weight from features (this is illustrative).
    y_reg = df['weight']
    X_reg = preprocessor.transform(df[feature_cols])
    Xtr, Xte, ytr, yte = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    reg = LGBMRegressor(random_state=42)
    reg.fit(Xtr, ytr)
    preds_reg = reg.predict(Xte)
    rmse = np.sqrt(mean_squared_error(yte, preds_reg))
    print("Weight regressor RMSE:", rmse)
    print("Weight regressor R2:", r2_score(yte, preds_reg))
    joblib.dump(reg, f"{config.MODEL_DIR}/weight_reg.joblib")

    print("Saved models and preprocessor in", config.MODEL_DIR)

if __name__ == "__main__":
    train_all()
