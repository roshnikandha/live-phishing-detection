
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data/processed/balanced_evaluation_dataset.csv"
MODEL_PATH = ROOT / "model_training/url_tfidf_logreg_v1.joblib"

OUTPUT_DIR = ROOT / "data/processed/predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "balanced_evaluation_results.csv"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading balanced evaluation dataset...")

df = pd.read_csv(TEST_PATH)

df["url"] = df["url"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.lower().str.strip()

df = df.drop_duplicates(subset="url")
df = df[df["label"].isin(["benign", "phishing"])].copy()

if df.empty:
    raise RuntimeError("No valid URLs found in the dataset.")

X = df["url"]
y = df["label"]

print("Total valid samples:", len(df))
print("Ground truth distribution:")
print(y.value_counts())


# ============================================================
# RECREATE THE SAME TRAIN-TEST SPLIT
# ============================================================

print("\nRecreating the 80/20 stratified test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Test sample size:", len(X_test))


# ============================================================
# LOAD SAVED TF-IDF LOGISTIC REGRESSION MODEL
# ============================================================

print("\nLoading saved TF-IDF model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Saved model not found: {MODEL_PATH}\n"
        "Train and save the TF-IDF Logistic Regression model first."
    )

artifact = joblib.load(MODEL_PATH)

vectorizer = artifact["vectorizer"]
model = artifact["model"]

print("TF-IDF vectorizer loaded.")
print("Logistic Regression model loaded.")


# ============================================================
# TRANSFORM TEST DATA
# ============================================================

print("\nTransforming test URLs using TF-IDF...")

X_test_vec = vectorizer.transform(X_test)


# ============================================================
# PREDICTIONS
# ============================================================

print("\nRunning predictions...")

predictions = model.predict(X_test_vec)

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X_test_vec)

    phishing_class_index = list(model.classes_).index("phishing")

    phishing_probabilities = probabilities[:, phishing_class_index]

else:
    phishing_probabilities = np.full(
        len(predictions),
        np.nan,
        dtype=np.float32,
    )


# ============================================================
# RESULTS
# ============================================================

y_true = y_test
y_pred = predictions

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    pos_label="phishing",
    zero_division=0,
)

recall = recall_score(
    y_true,
    y_pred,
    pos_label="phishing",
    zero_division=0,
)

f1 = f1_score(
    y_true,
    y_pred,
    pos_label="phishing",
    zero_division=0,
)


print("\n" + "=" * 60)
print("EVALUATION RESULTS — TF-IDF LOGISTIC REGRESSION")
print("=" * 60)

print("Sample size:", len(y_true))

print("\nGround truth distribution:")
print(y_true.value_counts())

print("\nPredicted distribution:")
print(pd.Series(y_pred).value_counts())

print("\nAccuracy:", round(accuracy, 4))
print("Phishing Precision:", round(precision, 4))
print("Phishing Recall:", round(recall, 4))
print("Phishing F1-score:", round(f1, 4))


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix")
print("Order: benign, phishing")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=["benign", "phishing"],
)

print(cm)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report")

print(
    classification_report(
        y_true,
        y_pred,
        labels=["benign", "phishing"],
        zero_division=0,
    )
)


# ============================================================
# SAVE PER-URL PREDICTIONS
# ============================================================

results = pd.DataFrame({
    "url": X_test.values,
    "true_label": y_true.values,
    "phishing_probability": phishing_probabilities,
    "predicted_label": y_pred,
})

results["correct_prediction"] = (
    results["true_label"] == results["predicted_label"]
)

results.to_csv(OUTPUT_CSV, index=False)

print("\nResults saved to:", OUTPUT_CSV)


# ============================================================
# FINAL NOTES
# ============================================================

print("\nIMPORTANT:")
print(
    "Metrics use the same 80/20 stratified split "
    "with random_state=42."
)
print(
    "Labels are proxy labels derived from Tranco and "
    "verified phishing feeds."
)
print(
    "Results should be treated as diagnostic and not "
    "as definitive real-world benchmark metrics."
)

print("=" * 60)
