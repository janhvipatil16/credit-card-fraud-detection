import json
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load the saved config and model once, when the server starts
with open("model_config.json") as f:
    config = json.load(f)
FEATURES = config["features"]
THRESHOLD = config["threshold"]

model = xgb.XGBClassifier()
model.load_model("fraud_model.json")
booster = model.get_booster()

app = FastAPI(title="Credit Card Fraud Detection API")


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(tx: Transaction):
    missing = [f for f in FEATURES if f not in tx.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    # Build the row in the exact training column order
    row = pd.DataFrame([[tx.features[f] for f in FEATURES]], columns=FEATURES)

    probability = float(model.predict_proba(row)[0, 1])

    # Per-feature contributions (log-odds); the last value is the bias term, so drop it
    contribs = booster.predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    top = sorted(zip(FEATURES, contribs), key=lambda x: abs(x[1]), reverse=True)[:3]

    return {
        "fraud_probability": round(probability, 4),
        "is_fraud": probability >= THRESHOLD,
        "threshold": THRESHOLD,
        "top_reasons": [
            {
                "feature": name,
                "value": tx.features[name],
                "pushes_toward": "fraud" if c > 0 else "normal",
                "impact": round(float(c), 3),
            }
            for name, c in top
        ],
    }