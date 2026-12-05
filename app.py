import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wine Cultivar Predictor", page_icon="🍷", layout="centered")

BASE = Path(__file__).parent
LABELS = {
    "alcohol": "Alcohol (%)",
    "flavanoids": "Flavanoids",
    "color_intensity": "Colour intensity",
    "proline": "Proline (mg/L)",
    "malic_acid": "Malic acid (g/L)",
    "alcalinity_of_ash": "Alcalinity of ash",
}


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.joblib")


@st.cache_data
def load_meta():
    with open(BASE / "model_meta.json") as fh:
        return json.load(fh)


st.title("🍷 Wine Cultivar Predictor")
st.write(
    "Move the sliders to describe a wine's chemical profile and the model "
    "predicts which of three grape cultivars it most likely came from."
)

# ---- Load model safely (friendly errors, no stack trace) ----
try:
    model = load_model()
    meta = load_meta()
except FileNotFoundError:
    st.error("The model file is missing. Run `python train_model.py` first to create it.")
    st.stop()
except Exception:
    st.error("Something went wrong while loading the model. Please try again later.")
    st.stop()

FEATURES = meta["features"]

# ---- Inputs ----
st.subheader("Wine chemistry")
def reset_inputs():
    for f in FEATURES:
        st.session_state[f] = float(meta["ranges"][f]["mean"])


for f in FEATURES:  # set defaults once
    st.session_state.setdefault(f, float(meta["ranges"][f]["mean"]))

st.button("Reset to average wine", on_click=reset_inputs)

cols = st.columns(2)
values = {}
for i, f in enumerate(FEATURES):
    r = meta["ranges"][f]
    with cols[i % 2]:
        values[f] = st.slider(
            LABELS.get(f, f),
            min_value=float(r["min"]),
            max_value=float(r["max"]),
            key=f,
        )

# ---- Prediction ----
if st.button("Predict", type="primary"):
    try:
        row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
        if row.isnull().any().any():
            raise ValueError("missing input")
        proba = model.predict_proba(row)[0]
    except Exception:
        st.warning("Those inputs could not be used. Please adjust the sliders and try again.")
        st.stop()

    best = int(proba.argmax())
    c1, c2 = st.columns(2)
    c1.metric("Predicted cultivar", meta["classes"][best])
    c2.metric("Confidence", f"{proba[best]:.0%}")

    st.write("**Probability for each cultivar**")
    st.bar_chart(pd.DataFrame({"Probability": proba}, index=meta["classes"]))

    if proba[best] < 0.6:
        st.info("The model is not very sure about this combination of values.")

with st.expander("About this model"):
    st.write(
        f"A Random Forest classifier trained on the classic UCI Wine dataset "
        f"(178 wines, 3 cultivars from one region of Italy), using {len(FEATURES)} "
        f"chemical measurements. Accuracy on held-out test data: "
        f"**{meta['accuracy']:.0%}**."
    )

st.caption(
    "A learning exercise built with Streamlit and scikit-learn. It describes a small "
    "historical dataset and is not advice. No personal data is collected."
)
