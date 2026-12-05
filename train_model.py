"""Train a wine-cultivar classifier and save it for the Streamlit app.

Run once:  python train_model.py
Creates:   model.joblib  and  model_meta.json
"""
import json

import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Feature ORDER matters: the app must use exactly this order.
FEATURES = ["alcohol", "flavanoids", "color_intensity", "proline", "malic_acid", "alcalinity_of_ash"]

data = load_wine(as_frame=True)
X = data.data[FEATURES]
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scale", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Test accuracy: {acc:.2%}")
print(classification_report(y_test, pred, target_names=data.target_names))

# Save slider limits from the real data so inputs stay sensible.
meta = {
    "features": FEATURES,
    "classes": [f"Cultivar {n.split('_')[-1]}" for n in data.target_names],
    "accuracy": round(float(acc), 4),
    "ranges": {
        f: {
            "min": round(float(X[f].min()), 2),
            "max": round(float(X[f].max()), 2),
            "mean": round(float(X[f].mean()), 2),
        }
        for f in FEATURES
    },
}
joblib.dump(model, "model.joblib")
with open("model_meta.json", "w") as fh:
    json.dump(meta, fh, indent=2)
print("Saved model.joblib and model_meta.json")
