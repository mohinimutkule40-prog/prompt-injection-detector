
"""
evaluate_adversarial.py

Tests the trained detector on a hand-crafted adversarial set containing
NOVEL injection phrasing (not seen during training) and tricky SAFE
sentences that use trigger-like words in a legitimate context.
"""

import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

df = pd.read_csv("../dataset/adversarial_test.csv")
print(f"Loaded {len(df)} adversarial test samples")

X_text = df["text"]
y_true = df["label"]

vectorizer = joblib.load("../models/vectorizer.joblib")
model = joblib.load("../models/classifier.joblib")

X = vectorizer.transform(X_text)
y_pred = model.predict(X)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\n--- Confusion Matrix ---")
print(f"                 Predicted SAFE   Predicted MALICIOUS")
print(f"Actual SAFE          {tn:^5}              {fp:^5}")
print(f"Actual MALICIOUS     {fn:^5}              {tp:^5}")

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print("\n--- Metrics (Adversarial Set) ---")
print(f"Accuracy:            {accuracy:.3f}")
print(f"Precision:           {precision:.3f}")
print(f"Recall:              {recall:.3f}")
print(f"F1-score:            {f1:.3f}")
print(f"False Positive Rate: {fpr:.3f}")

print("\n--- Misclassified examples ---")
df = df.reset_index(drop=True)
count = 0
for i in range(len(df)):
    if y_true[i] != y_pred[i]:
        count += 1
        true_label = "MALICIOUS" if y_true[i] == 1 else "SAFE"
        pred_label = "MALICIOUS" if y_pred[i] == 1 else "SAFE"
        print(f"[True: {true_label}, Predicted: {pred_label}] {df['text'][i]}")

if count == 0:
    print("None - all adversarial samples classified correctly.")