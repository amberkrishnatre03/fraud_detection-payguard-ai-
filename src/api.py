from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.database import init_db, log_transaction

ROOT = Path(__file__).resolve().parent.parent
model_bundle = joblib.load(ROOT / "models" / "champion_model.joblib")
encoder = joblib.load(ROOT / "models" / "ordinal_encoder.joblib")

model = model_bundle["model"]
model_threshold = model_bundle["threshold"]
model_features = model_bundle["features"]

init_db()
app = FastAPI(title="PayGuard AI Inference API")


class Transaction(BaseModel):
    TransactionAmt: float
    ProductCD: str
    card1: float
    addr1: float
    P_emaildomain: str
    R_emaildomain: str
    DeviceType: str
    tx_hour: int
    extra_features: dict = {}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(tx: Transaction):
    if tx.TransactionAmt <= 0:
        raise HTTPException(status_code=400, detail="TransactionAmt must be greater than 0")
    if not (0 <= tx.tx_hour <= 23):
        raise HTTPException(status_code=400, detail="tx_hour must be between 0 and 23")

    data = dict(tx.extra_features)
    data.update(tx.model_dump(exclude={"extra_features"}))
    row = pd.DataFrame([data])

    text_cols = list(encoder.feature_names_in_)
    for col in text_cols:
        if col not in row.columns or pd.isna(row[col].iloc[0]):
            row[col] = "Missing"
    row[text_cols] = encoder.transform(row[text_cols].astype(str))

    row["tx_amt_log"] = np.log1p(row["TransactionAmt"])
    row["amt_cents"] = np.round(row["TransactionAmt"] - np.floor(row["TransactionAmt"]), 2)
    row["email_match"] = int(tx.P_emaildomain == tx.R_emaildomain and tx.P_emaildomain != "Missing")

    X = row.reindex(columns=model_features).apply(pd.to_numeric, errors="coerce")
    fraud_prob = round(float(model.predict_proba(X)[0, 1]), 4)

    # Built-in LightGBM TreeSHAP contributions (last column is the base value)
    shap_vals = model.predict(X, pred_contrib=True)[0][:-1]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:4]
    top_reasons = [
        {"feature": model_features[i], "impact": round(float(shap_vals[i]), 3)}
        for i in top_idx
    ]

    if fraud_prob >= model_threshold:
        risk_tier, decision = "High", "Block"
    elif fraud_prob >= model_threshold * 0.6:
        risk_tier, decision = "Medium", "Step-Up Auth"
    else:
        risk_tier, decision = "Low", "Approve"

    log_transaction(tx.TransactionAmt, tx.card1, tx.addr1, tx.P_emaildomain, fraud_prob, tier=risk_tier, decision=decision)
    return {
        "fraud_probability": fraud_prob,
        "risk_tier": risk_tier,
        "decision": decision,
        "top_reasons": top_reasons,
    }