import pandas as pd
import sqlalchemy
from sqlalchemy import create_engine
import config

def upload_predictions_to_mysql(csv_path, table_name=config.PREDICTION_TABLE):
    # Read the prediction output file
    df = pd.read_csv(csv_path)
    db = config.DB

    # Display first few rows for confirmation
    print("Preview of CSV data:")
    print(df.head())

    # Connect to MySQL
    engine = create_engine(
        f"mysql+mysqlconnector://{db['user']}:{db['password']}@{db['host']}:{db['port']}/{db['database']}?charset=utf8mb4"
    )

    # Upload to MySQL — replace if table exists
    df.to_sql(table_name, con=engine, if_exists='replace', index=False)
    print(f"✅ Successfully uploaded {len(df)} rows to table `{table_name}` in database `{config.DB}`.")

if __name__ == "__main__":
    csv_file_path = "predictions_output.csv"  # change if needed
    upload_predictions_to_mysql(csv_file_path)
