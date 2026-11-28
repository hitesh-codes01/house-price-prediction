# app.py
# Streamlit app for the California House Price Predictor.

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH) as f:
        return json.load(f)


st.title("🏠 California House Price Predictor")
st.caption(
    "Learning project built on the 1990 California Housing dataset. "
    "Predicts the **median house value of a census block group (an area)**, "
    "not the price of a single house."
)

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model files not found. Run `python src/train_final.py` first.")
    st.stop()

model = load_model()
meta = load_metadata()

st.subheader("Enter area details")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input(
        "Median income (units of $10,000; 3.5 = $35,000)",
        min_value=0.5, max_value=15.0, value=3.5, step=0.1,
    )
    house_age = st.slider("Median house age (years)", 1, 52, 28)
    ave_rooms = st.number_input(
        "Average rooms per household", min_value=1.0, max_value=20.0, value=5.4, step=0.1
    )
    ave_bedrms = st.number_input(
        "Average bedrooms per household", min_value=0.5, max_value=5.0, value=1.1, step=0.1
    )

with col2:
    population = st.number_input(
        "Population of the area", min_value=3, max_value=35000, value=1400, step=50
    )
    ave_occup = st.number_input(
        "Average household members", min_value=1.0, max_value=10.0, value=3.0, step=0.1
    )
    latitude = st.number_input(
        "Latitude", min_value=32.5, max_value=42.0, value=34.0, step=0.01, format="%.2f"
    )
    longitude = st.number_input(
        "Longitude", min_value=-124.5, max_value=-114.0, value=-118.0, step=0.01, format="%.2f"
    )

if st.button("Predict price", type="primary"):
    if ave_bedrms > ave_rooms:
        st.error("Average bedrooms cannot be more than average rooms. Please fix the inputs.")
    else:
        # Same feature engineering as Phase 7
        row = {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
            "BedroomRatio": ave_bedrms / ave_rooms,
            "RoomsPerPerson": ave_rooms / ave_occup,
        }

        # Column order training jaisi hi honi chahiye
        input_df = pd.DataFrame([row])[meta["feature_columns"]]

        pred = float(model.predict(input_df)[0])
        price_usd = pred * 100_000

        st.success(f"Predicted median house value: **${price_usd:,.0f}**")

        mae_usd = meta["test_metrics"]["MAE"] * 100_000
        st.write(
            f"On held-out test data, this model's typical error (MAE) was about "
            f"**${mae_usd:,.0f}**. This is an average, not a guaranteed range."
        )

        if pred >= 4.9:
            st.warning(
                "The dataset's prices are capped at $500,000, so the model "
                "cannot reliably predict values near or above that."
            )

with st.expander("Limitations (please read)"):
    st.markdown(
        """
- Data is from the **1990 US Census**, so values do not reflect today's prices.
- Covers **California only**. Not valid for other states or countries (including India).
- Each row is an **area average**, not an individual house.
- Target is **capped at $500,000**, so high-end areas are under-predicted.
- Missing features: house condition, parking, schools, etc.
        """
    )