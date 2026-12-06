from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, recall_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

train = pd.read_parquet(FEATURES_DIR / "train_features.parquet")
val = pd.read_parquet(FEATURES_DIR / "val_features.parquet")
test = pd.read_parquet(FEATURES_DIR / "test_features.parquet")

X_train, y_train = train.drop(columns=["isFraud"]), train["isFraud"]
X_val, y_val = val.drop(columns=["isFraud"]), val["isFraud"]
X_test, y_test = test.drop(columns=["isFraud"]), test["isFraud"]

# --- STEP 1: PRE-TRAINING AUDIT ---
print("--- PRE-TRAINING AUDIT ---")
print(f"Train shape: {X_train.shape} | Fraud rate: {y_train.mean():.2%}")
print(f"Val shape  : {X_val.shape} | Fraud rate: {y_val.mean():.2%}")
print(f"Test shape : {X_test.shape} | Fraud rate: {y_test.mean():.2%}\n")

# --- STEP 2: COMPARE CANDIDATE MODELS ON VALIDATION SET ---
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

candidates = {
    "RandomForest": RandomForestClassifier(
        n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
        scale_pos_weight=scale_weight, eval_metric="aucpr", random_state=42, n_jobs=-1
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=800, learning_rate=0.03, num_leaves=63, colsample_bytree=0.7, subsample=0.8,
        subsample_freq=1, min_child_samples=50, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
    ),
}

champion_model, champion_name, best_val_pr = None, "", -1.0

print("--- MODEL COMPARISON (Validation Set) ---")
for name, model in candidates.items():
    model.fit(X_train, y_train)
    val_probs = model.predict_proba(X_val)[:, 1]
    val_roc = roc_auc_score(y_val, val_probs)
    val_pr = average_precision_score(y_val, val_probs)
    print(f"{name:12s} | Val ROC-AUC: {val_roc:.4f} | Val PR-AUC: {val_pr:.4f}")

    if val_pr > best_val_pr:
        best_val_pr, champion_model, champion_name = val_pr, model, name

# --- STEP 3: TUNE F2 THRESHOLD ON VALIDATION (PRIORITIZES FRAUD CAPTURE / RECALL) ---
val_probs = champion_model.predict_proba(X_val)[:, 1]
prec, rec, thresh = precision_recall_curve(y_val, val_probs)
beta = 2.0
f2 = (1 + beta**2) * (prec[:-1] * rec[:-1]) / ((beta**2 * prec[:-1]) + rec[:-1] + 1e-8)
best_thresh = float(thresh[np.argmax(f2)])

# --- STEP 4: EVALUATE CHAMPION ON LOCKED TEST SET ---
test_probs = champion_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= best_thresh).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

print(f"\n--- CHAMPION EVALUATION ({champion_name}) ---")
print(f"Best F2 Threshold (from Val): {best_thresh:.2f}")
print(f"Test ROC-AUC : {roc_auc_score(y_test, test_probs):.4f} | Test PR-AUC: {average_precision_score(y_test, test_probs):.4f}")
print(f"Test Recall  : {recall_score(y_test, test_preds):.2%} | Test F1: {f1_score(y_test, test_preds):.4f}")
print(f"Test Confusion Matrix -> Caught Fraud (TP): {tp:,} | Missed Fraud (FN): {fn:,} | False Alarms (FP): {fp:,}")

# --- STEP 5: SAVE CHAMPION ARTIFACT ---
artifact = {
    "model_name": champion_name,
    "model": champion_model,
    "threshold": best_thresh,
    "features": list(X_train.columns),
}
joblib.dump(artifact, MODELS_DIR / "champion_model.joblib")
print(f"\nSaved {champion_name} champion artifact to {MODELS_DIR / 'champion_model.joblib'}")