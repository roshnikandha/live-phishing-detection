from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "data/processed/consolidated_urls.csv"
MODEL_PATH = ROOT / "model_training/url_tfidf_logreg_v1.joblib"

OUT_DIR = ROOT / "data/processed/predictions/evaluation_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD DATA AND MODEL
# ============================================================

df = pd.read_csv(CSV_PATH)
artifact = joblib.load(MODEL_PATH)

vectorizer = artifact["vectorizer"]
model = artifact["model"]

# ============================================================
# PREPARE LABELS
# ============================================================

df["label"] = df["label"].astype(str).str.lower()

# phishing = 1, benign_candidate = 0
y_true = df["label"].map({
    "phishing": 1,
    "benign_candidate": 0,
})

valid = y_true.notna() & df["url"].notna()

df = df.loc[valid].copy()
y_true = y_true.loc[valid].astype(int).to_numpy()

# ============================================================
# MODEL PREDICTIONS
# ============================================================

urls = df["url"].astype(str).tolist()

X = vectorizer.transform(urls)

y_prob_all = model.predict_proba(X)

classes = [str(c).lower() for c in model.classes_]

phishing_aliases = {"phishing", "malicious", "1", "true", "bad"}

phishing_indices = [
    i for i, cls in enumerate(classes)
    if cls in phishing_aliases
]

if not phishing_indices:
    raise ValueError(
        f"Could not find phishing class in model classes: {classes}"
    )

phishing_index = phishing_indices[0]

y_prob = y_prob_all[:, phishing_index]

# Threshold = 0.5
y_pred = (y_prob >= 0.5).astype(int)

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_true, y_prob)

avg_precision = average_precision_score(y_true, y_prob)

print("\n========== TF-IDF + LOGISTIC REGRESSION ==========")
print(f"Total Samples      : {len(y_true)}")
print(f"Accuracy           : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision          : {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall             : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1 Score           : {f1:.4f} ({f1*100:.2f}%)")
print(f"ROC-AUC            : {roc_auc:.4f}")
print(f"Average Precision  : {avg_precision:.4f}")
print("=================================================\n")

# ============================================================
# 1. METRICS BAR CHART
# ============================================================

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
}

plt.figure(figsize=(8, 5))

bars = plt.bar(metrics.keys(), metrics.values())

plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("TF-IDF + Logistic Regression - Evaluation Metrics")

plt.bar_label(bars, fmt="%.3f", padding=3)

plt.tight_layout()

plt.savefig(
    OUT_DIR / "metrics_bar_chart.png",
    dpi=300
)

plt.show()

# ============================================================
# 2. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("TF-IDF + Logistic Regression - Confusion Matrix")

plt.colorbar()

plt.xticks([0, 1], ["Benign Candidate", "Phishing"])
plt.yticks([0, 1], ["Benign Candidate", "Phishing"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

plt.tight_layout()

plt.savefig(
    OUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

# ============================================================
# 3. ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(y_true, y_prob)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f"TF-IDF + Logistic Regression (AUC = {roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - TF-IDF + Logistic Regression")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUT_DIR / "roc_curve.png",
    dpi=300
)

plt.show()

# ============================================================
# 4. PRECISION-RECALL CURVE
# ============================================================

pr_precision, pr_recall, _ = precision_recall_curve(
    y_true, y_prob
)

plt.figure(figsize=(7, 6))

plt.plot(
    pr_recall,
    pr_precision,
    label=f"TF-IDF + Logistic Regression (AP = {avg_precision:.3f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title("Precision-Recall Curve - TF-IDF + Logistic Regression")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    OUT_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.show()

# ============================================================
# 5. PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    y_prob[y_true == 0],
    bins=30,
    alpha=0.7,
    label="Benign Candidates"
)

plt.hist(
    y_prob[y_true == 1],
    bins=30,
    alpha=0.7,
    label="Phishing URLs"
)

plt.axvline(
    0.5,
    linestyle="--",
    label="Threshold = 0.5"
)

plt.xlabel("Predicted Phishing Probability")
plt.ylabel("Number of URLs")

plt.title("Phishing Probability Distribution - TF-IDF Model")

plt.legend()

plt.tight_layout()

plt.savefig(
    OUT_DIR / "probability_distribution.png",
    dpi=300
)

plt.show()

# ============================================================
# COMPLETE
# ============================================================

print("All plots saved successfully!")
print("Output directory:", OUT_DIR)