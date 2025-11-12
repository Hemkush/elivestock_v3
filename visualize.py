# visualize.py
import matplotlib.pyplot as plt
import pandas as pd
from db_connect import get_engine
import config

def plot_disease_by_date():
    engine = get_engine()
    df = pd.read_sql(f"SELECT event_date_time, disease FROM {config.SOURCE_TABLE}", engine)
    df['event_date_time'] = pd.to_datetime(df['event_date_time'])
    df['disease_present'] = df['disease'].fillna('None').apply(lambda x: 0 if str(x).strip().lower() in ['none','','na'] else 1)
    daily = df.groupby(df['event_date_time'].dt.date)['disease_present'].sum()
    plt.figure(figsize=(10,4))
    daily.plot()
    plt.title("Daily disease events")
    plt.xlabel("Date")
    plt.ylabel("Number of disease events")
    plt.tight_layout()
    plt.show()

def plot_geo():
    engine = get_engine()
    df = pd.read_sql(f"SELECT latitude, longitude, disease FROM {config.SOURCE_TABLE} WHERE latitude IS NOT NULL", engine)
    df['disease_present'] = df['disease'].fillna('None').apply(lambda x: 0 if str(x).strip().lower() in ['none','','na'] else 1)
    plt.figure(figsize=(8,6))
    plt.scatter(df['longitude'], df['latitude'], s=10, c=df['disease_present'])
    plt.title("Geographical distribution of disease presence")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.colorbar(label='disease_present')
    plt.show()

if __name__ == "__main__":
    plot_disease_by_date()
    plot_geo()
