from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR = ROOT / "models"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_parquet(PROCESSED_DIR / "train_clean.parquet")
val = pd.read_parquet(PROCESSED_DIR / "val_clean.parquet")
test = pd.read_parquet(PROCESSED_DIR / "test_clean.parquet")
encoder = joblib.load(MODELS_DIR / "ordinal_encoder.joblib")

# Look up the exact encoded number assigned to "Missing" for email columns
text_cols = list(encoder.feature_names_in_)
p_missing = float(encoder.categories_[text_cols.index("P_emaildomain")].tolist().index("Missing"))

# --- STEP 1: PRE-FEATURE AUDIT ---
print("--- PRE-FEATURE AUDIT ---")
print(f"Input shapes -> Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
print(f"TransactionAmt skewness (train): {train['TransactionAmt'].skew():.2f}")

# --- STEP 2: ENGINEER FEATURES (FIT ONLY ON TRAIN) ---
# 1. Time features, log amount, decimal cents, and true email match
for split in [train, val, test]:
    tx_time = pd.to_datetime(split["Transaction_date"])
    split["tx_hour"] = tx_time.dt.hour
    split["tx_day_of_week"] = tx_time.dt.day_of_week
    split["tx_amt_log"] = np.log1p(split["TransactionAmt"])
    split["amt_cents"] = np.round(split["TransactionAmt"] - np.floor(split["TransactionAmt"]), 2)
    split["email_match"] = (
        (split["P_emaildomain"] == split["R_emaildomain"]) & (split["P_emaildomain"] != p_missing)
    ).astype(int)

train = train.drop(columns=["Transaction_date"])
val = val.drop(columns=["Transaction_date"])
test = test.drop(columns=["Transaction_date"])

# 2. Frequency counts for card, address, and email domains (fit on train only)
freq_cols = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain"]
for col in freq_cols:
    train_counts = train[col].value_counts()
    for split in [train, val, test]:
        split[f"{col}_tx_count"] = split[col].map(train_counts).fillna(0)

# 3. Spending ratio compared to card1's average spend (fit on train only)
card_avg_spend = train.groupby("card1")["TransactionAmt"].mean()
global_avg_spend = train["TransactionAmt"].mean()
for split in [train, val, test]:
    expected_spend = split["card1"].map(card_avg_spend).fillna(global_avg_spend)
    split["amt_vs_card_avg"] = split["TransactionAmt"] / expected_spend

# 4. Card + billing region combination count (fit on train only)
for split in [train, val, test]:
    split["card1_addr1"] = split["card1"].astype(str) + "_" + split["addr1"].astype(str)

card_addr_counts = train["card1_addr1"].value_counts()
for split in [train, val, test]:
    split["card1_addr1_tx_count"] = split["card1_addr1"].map(card_addr_counts).fillna(0)

train = train.drop(columns=["card1_addr1"])
val = val.drop(columns=["card1_addr1"])
test = test.drop(columns=["card1_addr1"])

# --- STEP 3: POST-FEATURE AUDIT ---
new_cols = [
    "tx_hour", "tx_day_of_week", "tx_amt_log", "amt_cents", "email_match",
    "amt_vs_card_avg", "card1_addr1_tx_count",
] + [f"{c}_tx_count" for c in freq_cols]

print("\n--- POST-FEATURE AUDIT ---")
print(f"Output shapes -> Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
print(f"tx_amt_log skewness (train)  : {train['tx_amt_log'].skew():.2f}")
print(f"NaNs in engineered features  : {train[new_cols].isna().sum().sum()}")

# --- STEP 4: SAVE FEATURE DATASETS ---
train.to_parquet(FEATURES_DIR / "train_features.parquet", index=False)
val.to_parquet(FEATURES_DIR / "val_features.parquet", index=False)
test.to_parquet(FEATURES_DIR / "test_features.parquet", index=False)

print(f"\nSaved feature splits to {FEATURES_DIR}")