# db_connect.py
from sqlalchemy import create_engine
import pandas as pd
import config

def get_engine():
    db = config.DB
    conn_str = f"mysql+mysqlconnector://{db['user']}:{db['password']}@{db['host']}:{db['port']}/{db['database']}?charset=utf8mb4"
    engine = create_engine(conn_str, pool_pre_ping=True)
    return engine

def read_table(table_name, columns="*", chunksize=None):
    engine = get_engine()
    sql = f"SELECT {columns} FROM {table_name}"
    return pd.read_sql(sql, engine, chunksize=chunksize)

def write_df_to_table(df, table_name, if_exists="replace"):
    engine = get_engine()
    df.to_sql(table_name, engine, if_exists=if_exists, index=False)
