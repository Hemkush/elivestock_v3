# config.py
DB = {
    "user": "root",
    "password": "",
    "host": "localhost",
    "port": 3306,
    "database": "livestock_db_2.0"
}

SOURCE_TABLE = "livestock_data_v3"          # change if table name differs
PRED_TABLE_DISEASE = "pred_disease_presence"
PRED_TABLE_DISEASE_TYPE = "pred_disease_type"
PRED_TABLE_WEIGHT = "pred_weight"
PREDICTION_TABLE = "prediction_results"

MODEL_DIR = "models"

