"""
Train a Random Forest classifier on the MFCC features (ESC-10).

What this script does:
1. Loads data/features.csv.
2. Splits by the predefined folds: folds 1-4 = train, fold 5 = test.
   (Files from the same original recording share a fold, so this avoids
   data leakage between train and test.)
3. Trains a Random Forest and prints accuracy + per-class report.
4. Saves what the dashboard needs:
   - models/model.joblib      : trained model
   - data/test_results.csv    : for each test file -> true label, predicted
                                label, and the probability of every class
"""

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/features.csv")
feature_cols = [c for c in df.columns if c.startswith("mfcc_")]

train = df[df["fold"] != 5]
test = df[df["fold"] == 5].reset_index(drop=True)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(train[feature_cols], train["category"])

pred = model.predict(test[feature_cols])
proba = model.predict_proba(test[feature_cols])

print("Accuracy:", round(accuracy_score(test["category"], pred), 3))
print(classification_report(test["category"], pred))

# Save model
joblib.dump(model, "models/model.joblib")

# Save test results (true, predicted, probability per class)
results = pd.DataFrame(proba, columns=model.classes_)
results.insert(0, "filename", test["filename"])
results.insert(1, "true", test["category"])
results.insert(2, "pred", pred)
results.to_csv("data/test_results.csv", index=False)
print("Saved models/model.joblib and data/test_results.csv")