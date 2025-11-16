# src/train.py

import os
import joblib
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Sklearn imports
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error

# Local imports
from db_utils import load_csv_to_mysql

load_dotenv()

# -------------------------------------------------------------------
# Load dataset safely
# -------------------------------------------------------------------
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "..", "data", "train.csv")

    print("Loading dataset from:", data_path)
    df = pd.read_csv(data_path)

    return df


# -------------------------------------------------------------------
# Feature selection
# -------------------------------------------------------------------
def basic_feature_set(df):
    features = [
        "OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF",
        "FullBath", "YearBuilt", "YearRemodAdd", "LotArea", "MasVnrArea"
    ]

    # Add Neighborhood if present
    if "Neighborhood" in df.columns:
        features.append("Neighborhood")

    features = [f for f in features if f in df.columns]

    return df[features], df["SalePrice"]


# -------------------------------------------------------------------
# Build ML pipeline
# -------------------------------------------------------------------
def build_pipeline(num_cols, cat_cols):

    # Safe OneHotEncoder for ALL sklearn versions
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    num_transformer = Pipeline(steps=[("scaler", StandardScaler())])

    cat_transformer = Pipeline(steps=[("onehot", encoder)])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols)
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", LinearRegression())
        ]
    )

    return model


# -------------------------------------------------------------------
# MAIN TRAINING
# -------------------------------------------------------------------
def main():

    print("\n====== STEP 1: LOADING DATA ======")
    df = load_data()

    print("Saving raw CSV to MySQL (houses_raw)...")
    load_csv_to_mysql(os.path.join(os.path.dirname(__file__), "..", "data", "train.csv"), if_exists="replace")

    X, y = basic_feature_set(df)

    # Split dataset
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    print("Numeric columns:", num_cols)
    print("Categorical columns:", cat_cols)

    # Build model pipeline
    pipeline = build_pipeline(num_cols, cat_cols)

    # -------------------------------------------------------------------
    # Cross-validation
    # -------------------------------------------------------------------
    print("\n====== STEP 2: CROSS-VALIDATION ======")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=kf,
        scoring="neg_root_mean_squared_error"
    )

    cv_rmse = -np.mean(cv_scores)
    print(f"CV RMSE: {cv_rmse:.2f}")

    # -------------------------------------------------------------------
    # Final model training
    # -------------------------------------------------------------------
    print("\n====== STEP 3: TRAIN FINAL MODEL ======")

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_val)

    # safe RMSE
    try:
        val_rmse = mean_squared_error(y_val, preds, squared=False)
    except:
        from math import sqrt
        val_rmse = sqrt(mean_squared_error(y_val, preds))

    print(f"Validation RMSE: {val_rmse:.2f}")

    # -------------------------------------------------------------------
    # Save model
    # -------------------------------------------------------------------
    print("\n====== STEP 4: SAVING MODEL ======")

    model_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "house_price_model.joblib")
    joblib.dump(pipeline, model_path)

    print(f"✅ Model saved successfully at: {model_path}\n")


if __name__ == "__main__":
    main()
