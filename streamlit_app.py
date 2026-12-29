import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from house_price import FEATURES, FURNISHING

MODEL_PATH = Path(__file__).with_name("linear_regression_model.pkl")

st.set_page_config(page_title="House Price Prediction", layout="centered")


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


st.title("House Price Prediction")
st.write("Estimate a house price with a linear regression model trained on 436 houses.")

if not MODEL_PATH.exists():
    st.error("`linear_regression_model.pkl` is missing. Run the notebook to create it.")
    st.stop()

saved = load_model()
model, metrics = saved["model"], saved["metrics"]

# Limits are the ranges in Housing.csv: the model knows nothing about houses outside them.
# Defaults are the typical (median or most common) house.
st.header("House details")
left, right = st.columns(2)
with left:
    area = st.number_input("Area", min_value=1650, max_value=16200, value=4600, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=6, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=4, value=1)
    stories = st.number_input("Stories", min_value=1, max_value=4, value=2)
    parking = st.number_input("Parking spaces", min_value=0, max_value=3, value=0)
    furnishingstatus = st.selectbox("Furnishing", FURNISHING, index=1)
with right:
    mainroad = st.selectbox("On a main road?", ["no", "yes"], index=1)
    guestroom = st.selectbox("Guest room?", ["no", "yes"])
    basement = st.selectbox("Basement?", ["no", "yes"])
    hotwaterheating = st.selectbox("Hot water heating?", ["no", "yes"])
    airconditioning = st.selectbox("Air conditioning?", ["no", "yes"])
    prefarea = st.selectbox("Preferred area?", ["no", "yes"])

house = pd.DataFrame(
    [
        {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "parking": parking,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "prefarea": prefarea,
            "furnishingstatus": furnishingstatus,
        }
    ]
)[FEATURES]

if st.button("Predict price", type="primary"):
    st.success(f"Predicted price: {model.predict(house)[0]:,.0f}")
    st.caption(f"On houses it had not seen, the model was off by {metrics['mae']:,.0f} on average.")
    area_cap = model.named_steps["prepare"].named_transformers_["area"].upper_["area"]
    if area > area_cap:
        st.info(f"Few houses are this large, so the model treats any area above {area_cap:,.0f} as {area_cap:,.0f}.")

st.divider()
st.caption(
    f"Test R² {metrics['r2']:.2f}; average {metrics['r2_mean_100_splits']:.2f} over 100 random splits. "
    "Prices are in the dataset's own units. A learning project, not a valuation tool."
)
