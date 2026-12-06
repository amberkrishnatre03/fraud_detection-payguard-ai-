from pathlib import Path
from datasets import load_dataset
import pandas as pd

# Always point to the top-level FRAUD_DETECTION/data folder
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# 1. Load dataset (cached locally from Hugging Face)
print("Loading dataset...")
ds = load_dataset("TabArena/BeyondArena", name="ieee_fraud_detection", split="train")
df = ds.to_pandas()

print("Dataset shape:", df.shape)

# 2. Sort chronologically by TransactionID
df = df.sort_values("TransactionID").reset_index(drop=True)

# 3. Split into 70% Train, 15% Validation, 15% Test
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_df = df.iloc[:train_end]
val_df = df.iloc[train_end:val_end]
test_df = df.iloc[val_end:]

print(f"Train shape: {train_df.shape} | Fraud rate: {train_df['isFraud'].mean()*100:.2f}%")
print(f"Val shape:   {val_df.shape} | Fraud rate: {val_df['isFraud'].mean()*100:.2f}%")
print(f"Test shape:  {test_df.shape} | Fraud rate: {test_df['isFraud'].mean()*100:.2f}%")

# 4. Save splits inside the top-level data/ folder
train_df.to_parquet(DATA_DIR / "train.parquet", index=False)
val_df.to_parquet(DATA_DIR / "val.parquet", index=False)
test_df.to_parquet(DATA_DIR / "test.parquet", index=False)

print(f"Saved train.parquet, val.parquet, and test.parquet to {DATA_DIR}")