# src/app.py
import streamlit as st
import pandas as pd
import joblib
import os
import json
from db_utils import get_engine, save_predictions_to_db
from sqlalchemy import text


# -------------------------
# FIX: SAFE MODEL PATH
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # C:/house/src
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "house_price_model.joblib")

st.write("Loading model from:", MODEL_PATH)  # Debug print


# -------------------------
# Load Model (cached)
# -------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model file not found at: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)


# -------------------------
# Generic prediction wrapper
# -------------------------
def predict_df(model, df):
    try:
        preds = model.predict(df)
        return preds
    except Exception as e:
        st.error("Prediction failed! Check your input columns.")
        st.error(str(e))
        st.stop()


# -------------------------
# Sample Data from MySQL
# -------------------------
def fetch_sample_from_db(limit=10):
    engine = get_engine()
    q = "SELECT * FROM houses_raw LIMIT :limit"
    with engine.connect() as conn:
        df = pd.read_sql(text(q), conn, params={"limit": limit})
    return df


# ================================
#        STREAMLIT UI
# ================================
def main():

    st.title("🏡 House Price Prediction (Ames Dataset)")
    st.caption("Model Loaded From: " + MODEL_PATH)

    model = load_model()

    st.sidebar.header("Run Mode")
    mode = st.sidebar.selectbox("Choose mode:", ["Single input", "Upload CSV", "Sample from DB"])

    # ----------------------------------------------------
    # MODE 1: Single Input Form
    # ----------------------------------------------------
    if mode == "Single input":
        st.header("🔹 Predict Single House Price")

        # Inputs
        data = {
            "OverallQual": st.number_input("OverallQual (1-10)", 1, 10, 6),
            "GrLivArea": st.number_input("GrLivArea", 0, 10000, 1500),
            "GarageCars": st.number_input("GarageCars", 0, 5, 2),
            "TotalBsmtSF": st.number_input("TotalBsmtSF", 0, 4000, 800),
            "FullBath": st.number_input("FullBath", 0, 5, 2),
            "YearBuilt": st.number_input("YearBuilt", 1800, 2025, 2000),
            "YearRemodAdd": st.number_input("YearRemodAdd", 1800, 2025, 2005),
            "LotArea": st.number_input("LotArea", 0, 100000, 9000),
            "MasVnrArea": st.number_input("MasVnrArea", 0, 2000, 100),
            "Neighborhood": st.text_input("Neighborhood", "NAmes")
        }

        df_input = pd.DataFrame([data])

        if st.button("Predict"):
            pred = predict_df(model, df_input)[0]
            st.success(f"Predicted SalePrice: **${pred:,.2f}**")

            # Save prediction to DB
            save_predictions_to_db(pd.DataFrame([{
                "house_id": None,
                "predicted_price": float(pred),
                "input_json": json.dumps(data)
            }]))

            st.info("Prediction saved to MySQL database.")


    # ----------------------------------------------------
    # MODE 2: Upload CSV
    # ----------------------------------------------------
    elif mode == "Upload CSV":
        st.header("📤 Batch Prediction From CSV")

        file = st.file_uploader("Upload CSV file", type=["csv"])

        if file:
            df = pd.read_csv(file)
            st.write("Preview:", df.head())

            if st.button("Predict CSV"):
                preds = predict_df(model, df)
                df["predicted_price"] = preds

                st.write(df.head())

                # Save predictions to DB (correct format)
                save_df = pd.DataFrame({
                    "house_id": df.get("Id", pd.Series([None] * len(df))),
                    "predicted_price": df["predicted_price"],
                    "input_json": df.drop(columns=["predicted_price"], errors="ignore").to_json(orient="records")
                })

                save_predictions_to_db(save_df)
                st.success("Predictions saved to DB.")


    # ----------------------------------------------------
    # MODE 3: Sample Data from DB
    # ----------------------------------------------------
    else:
        st.header("📦 Predict Using Sample DB Rows")

        df = fetch_sample_from_db(limit=10)
        st.write(df)

        if st.button("Predict Sample"):
            preds = predict_df(model, df)
            df["predicted_price"] = preds
            st.write(df)

            save_df = pd.DataFrame({
                "house_id": df.get("Id", pd.Series([None] * len(df))),
                "predicted_price": df["predicted_price"],
                "input_json": df.drop(columns=["predicted_price"], errors="ignore").to_json(orient="records")
            })

            save_predictions_to_db(save_df)
            st.success("Predictions saved to DB.")


# Run App
if __name__ == "__main__":
    main()
