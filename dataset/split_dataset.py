
"""
split_dataset.py

Splits injection_dataset.csv into train/validation/test sets.
Uses stratified splitting so each split keeps the same SAFE:MALICIOUS ratio.

Run this AFTER generate_dataset.py has created injection_dataset.csv.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the full dataset
df = pd.read_csv("injection_dataset.csv")
print(f"Loaded {len(df)} total rows")

# 2. First split: 70% train, 30% temp (which becomes val+test)
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],   # keep SAFE/MALICIOUS ratio equal
    random_state=42          # reproducible
)

# 3. Second split: split temp 50/50 -> 15% val, 15% test overall
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

# 4. Save each split to its own CSV
train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

# 5. Print a summary so we can verify the split is correct
def summarize(name, split_df):
    safe = (split_df["label"] == 0).sum()
    mal = (split_df["label"] == 1).sum()
    print(f"{name}: {len(split_df)} rows  (SAFE={safe}, MALICIOUS={mal})")

print()
summarize("train.csv", train_df)
summarize("val.csv", val_df)
summarize("test.csv", test_df)