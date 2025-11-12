# data_prep.py
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import os
import config
from db_connect import get_engine

def load_from_db(limit=None):
    engine = get_engine()
    sql = f"SELECT * FROM {config.SOURCE_TABLE}"
    if limit:
        sql += f" LIMIT {limit}"
    df = pd.read_sql(sql, engine)
    return df

def parse_dates(df):
    # source datetime columns are stored as text
    df['birth_date_time'] = pd.to_datetime(df['birth_date_time'], format="%Y-%m-%d %H:%M:%S", errors='coerce')
    df['event_date_time'] = pd.to_datetime(df['event_date_time'], format="%Y-%m-%d %H:%M:%S", errors='coerce')
    df['death_date_time'] = pd.to_datetime(df['death_date_time'], format="%Y-%m-%d %H:%M:%S", errors='coerce')
    return df

def add_features(df):
    # Ensure required columns exist
    df['species'] = df['species'].fillna('CATTLE')
    df['sex'] = df['sex'].fillna('UNKNOWN')

    # age at event (days)
    df['age_at_event_days'] = (df['event_date_time'] - df['birth_date_time']).dt.days.clip(lower=0).fillna(0).astype(int)

    # month and season
    df['event_month'] = df['event_date_time'].dt.month.fillna(0).astype(int)
    # season (southern hemisphere mapping could be adjusted)
    df['event_season'] = ((df['event_month'] % 12 + 3) // 3).fillna(0).astype(int)

    # disease_present binary (normalize disease text)
    df['disease'] = df['disease'].fillna('None').astype(str)
    df['disease_present'] = np.where(df['disease'].str.strip().str.lower().isin(['none','','na','n/a']), 0, 1)

    # death flag
    df['death_flag'] = np.where(df['death_type'].fillna('').str.strip().str.upper() == 'ALIVE', 0, 1)

    # per-tag event count (past events)
    df = df.sort_values(['e_livestock_tag','event_date_time'])
    df['past_event_count_by_tag'] = df.groupby('e_livestock_tag').cumcount()

    # last event type for tag
    df['last_event_type'] = df.groupby('e_livestock_tag')['event_type'].shift(1).fillna('NONE')

    # simple days since last vaccination per tag
    df['days_since_last_vaccination'] = -1
    last_vax = {}
    for idx, row in df.iterrows():
        tag = row['e_livestock_tag']
        if tag not in last_vax:
            last_vax[tag] = None
        last = last_vax[tag]
        if last is not None:
            df.at[idx, 'days_since_last_vaccination'] = (row['event_date_time'] - last).days
        if str(row['event_type']).upper() == 'VACCINATION':
            last_vax[tag] = row['event_date_time']
    df['days_since_last_vaccination'] = df['days_since_last_vaccination'].fillna(-1).astype(int)

    # farm-level aggregations
    farm_stats = df.groupby('farm_id').agg(
        farm_event_count=('e_livestock_tag','count'),
        farm_disease_count=('disease_present','sum'),
        farm_avg_weight=('weight','mean')
    ).reset_index()
    farm_stats['farm_disease_rate'] = farm_stats['farm_disease_count'] / farm_stats['farm_event_count']
    df = df.merge(farm_stats[['farm_id','farm_event_count','farm_disease_rate','farm_avg_weight']], on='farm_id', how='left')

    # fill missing numeric fields
    df['weight'] = df['weight'].fillna(df['weight'].median())
    df['latitude'] = df['latitude'].fillna(0.0)
    df['longitude'] = df['longitude'].fillna(0.0)

    return df

def build_preprocessor(save_path=None):
    # Define features we will use
    numeric_features = ['age_at_event_days','days_since_last_vaccination','past_event_count_by_tag','weight','latitude','longitude','farm_event_count','farm_disease_rate','farm_avg_weight']
    categorical_features = ['sex','species','event_type','dip_chemical','dip_type','last_event_type','country']

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        joblib.dump(preprocessor, f"{save_path}/preprocessor.joblib")

    return preprocessor, numeric_features, categorical_features

if __name__ == "__main__":
    # quick local test
    df = load_from_db(limit=1000)
    df = parse_dates(df)
    df = add_features(df)
    preprocessor, _, _ = build_preprocessor(save_path=config.MODEL_DIR)
    print("Prepared sample:", df.shape)
