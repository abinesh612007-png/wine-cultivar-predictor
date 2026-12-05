# 🍷 Wine Cultivar Predictor – Streamlit ML Web App

An interactive web app that wraps a trained scikit-learn model. Move the sliders
to describe a wine's chemistry and get a live prediction with probabilities.

**Live app:** <paste your Streamlit Cloud link>

## Features
- Random Forest model (~97% test accuracy) saved/loaded with `joblib`
- Sliders with limits taken from the real training data
- Prediction shown with `st.metric` and a probability bar chart
- Model cached with `@st.cache_resource`
- Friendly messages for a missing model file or invalid input
- Educational caption; no personal data collected

## Run locally
```bash
pip install -r requirements.txt
python train_model.py      # creates model.joblib + model_meta.json
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `train_model.py` | Trains and saves the model + slider ranges |
| `app.py` | Streamlit interface |
| `model.joblib`, `model_meta.json` | Saved model and metadata |
| `requirements.txt` | Dependencies |

## Data
UCI Wine dataset (178 samples, 3 cultivars) via `sklearn.datasets.load_wine`.
