
"""
evaluate.py

Evaluates the trained detector on the held-out test.csv set.
Reports Accuracy, Precision, Recall, F1, False Positive Rate,
and a Confusion Matrix.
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

# 1. Load the test set (never used until now)
test_df = pd.read_csv("../dataset/test.csv")
print(f"Loaded {len(test_df)} test samples")

X_test_text = test_df["text"]
y_true = test_df["label"]

# 2. Load the saved vectorizer and model
vectorizer = joblib.load("../models/vectorizer.joblib")
model = joblib.load("../models/classifier.joblib")

# 3. Convert test text using the SAME vectorizer (fitted only on train data)
X_test = vectorizer.transform(X_test_text)

# 4. Predict
y_pred = model.predict(X_test)

# 5. Confusion matrix: [ [TN, FP], [FN, TP] ]
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\n--- Confusion Matrix ---")
print(f"                 Predicted SAFE   Predicted MALICIOUS")
print(f"Actual SAFE          {tn:^5}              {fp:^5}")
print(f"Actual MALICIOUS     {fn:^5}              {tp:^5}")

# 6. Metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print("\n--- Metrics ---")
print(f"Accuracy:            {accuracy:.3f}")
print(f"Precision:           {precision:.3f}")
print(f"Recall:              {recall:.3f}")
print(f"F1-score:            {f1:.3f}")
print(f"False Positive Rate: {fpr:.3f}")

# 7. Show which specific examples were misclassified (useful for your report)
print("\n--- Misclassified examples ---")
test_df = test_df.reset_index(drop=True)
misclassified = 0
for i in range(len(test_df)):
    if y_true[i] != y_pred[i]:
        misclassified += 1
        true_label = "MALICIOUS" if y_true[i] == 1 else "SAFE"
        pred_label = "MALICIOUS" if y_pred[i] == 1 else "SAFE"
        print(f"[True: {true_label}, Predicted: {pred_label}] {test_df['text'][i]}")

if misclassified == 0:
    print("None - all test samples classified correctly.")