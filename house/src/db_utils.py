# src/db_utils.py
import os
from sqlalchemy import create_engine
from dotenv import load_dotenv
import pandas as pd
load_dotenv()

def get_engine():
    user = os.getenv("DB_USER")
    pw = os.getenv("DB_PASS")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    db = os.getenv("DB_NAME")
    url = f"mysql+mysqlconnector://{user}:{pw}@{host}:{port}/{db}"
    engine = create_engine(url, echo=False)
    return engine

def load_csv_to_mysql(csv_path, table_name="houses_raw", if_exists="replace"):
    engine = get_engine()
    df = pd.read_csv(csv_path)
    df.to_sql(table_name, con=engine, if_exists=if_exists, index=False)
    print(f"Loaded {len(df)} rows to {table_name}")

def save_predictions_to_db(df_preds):
    engine = get_engine()
    df_preds.to_sql("predictions", con=engine, if_exists='append', index=False)
