from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_parquet(RAW_DIR / "train.parquet")
val = pd.read_parquet(RAW_DIR / "val.parquet")
test = pd.read_parquet(RAW_DIR / "test.parquet")

# --- STEP 1: AUDIT RAW DATA ---
text_cols = train.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = train.select_dtypes(include="number").columns.tolist()

print("--- RAW DATA AUDIT ---")
print(f"Shapes -> Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
print(f"Duplicate rows in train : {train.duplicated().sum()}")
print(f"Infinite values in train: {np.isinf(train[num_cols]).sum().sum()}")
print(f"Text columns ({len(text_cols)}) missing cells   : {train[text_cols].isna().sum().sum():,}")
print(f"Numeric columns ({len(num_cols)}) missing cells: {train[num_cols].isna().sum().sum():,}")

# --- STEP 2: CLEAN & ENCODE (FIT ONLY ON TRAIN) ---
train = train.drop_duplicates()
train = train.replace([np.inf, -np.inf], np.nan)
val = val.replace([np.inf, -np.inf], np.nan)
test = test.replace([np.inf, -np.inf], np.nan)

id_cols = ["TransactionID", "uid", "day"]
train = train.drop(columns=id_cols, errors="ignore")
val = val.drop(columns=id_cols, errors="ignore")
test = test.drop(columns=id_cols, errors="ignore")

train[text_cols] = train[text_cols].fillna("Missing")
val[text_cols] = val[text_cols].fillna("Missing")
test[text_cols] = test[text_cols].fillna("Missing")

# Ordinal encoding keeps tree models compact; unknown categories in future data map to -1
encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
train[text_cols] = encoder.fit_transform(train[text_cols])
val[text_cols] = encoder.transform(val[text_cols])
test[text_cols] = encoder.transform(test[text_cols])

# --- STEP 3: VERIFY AFTER CLEANING ---
print("\n--- POST-CLEANING AUDIT ---")
print(f"Shapes -> Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
print(f"Unencoded text columns left: {len(train.select_dtypes(include=['object', 'string']).columns)}")
print(f"Missing values in encoded text cols: {train[text_cols].isna().sum().sum()}")

# --- STEP 4: SAVE CLEANED SPLITS & ENCODER ---
train.to_parquet(PROCESSED_DIR / "train_clean.parquet", index=False)
val.to_parquet(PROCESSED_DIR / "val_clean.parquet", index=False)
test.to_parquet(PROCESSED_DIR / "test_clean.parquet", index=False)
joblib.dump(encoder, MODELS_DIR / "ordinal_encoder.joblib")

print(f"\nSaved cleaned splits to {PROCESSED_DIR}")