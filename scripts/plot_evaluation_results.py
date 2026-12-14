from pathlib import Path

import pandas as pd
import numpy as np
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

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data/processed/predictions/balanced_evaluation_results.csv"
OUT_DIR = ROOT / "data/processed/predictions/evaluation_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

y_true = (df["true_label"].str.lower() == "phishing").astype(int)
y_prob = df["phishing_probability"].astype(float)
y_pred = (y_prob >= 0.5).astype(int)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_true, y_prob)
avg_precision = average_precision_score(y_true, y_prob)

print("\n========== FINAL EVALUATION METRICS ==========")
print(f"Accuracy          : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision         : {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall            : {recall:.4f} ({recall*100:.2f}%)")
print(f"F1 Score          : {f1:.4f} ({f1*100:.2f}%)")
print(f"ROC-AUC           : {roc_auc:.4f}")
print(f"Average Precision : {avg_precision:.4f}")
print("=============================================\n")

# 1. Metrics bar chart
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
plt.title("Model Evaluation Metrics")
plt.bar_label(bars, fmt="%.3f", padding=3)
plt.tight_layout()
plt.savefig(OUT_DIR / "metrics_bar_chart.png", dpi=300)
plt.show()

# 2. Confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["Benign", "Phishing"])
plt.yticks([0, 1], ["Benign", "Phishing"])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)

plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=300)
plt.show()

# 3. ROC curve
fpr, tpr, _ = roc_curve(y_true, y_prob)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"Hybrid Model (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "roc_curve.png", dpi=300)
plt.show()

# 4. Precision-Recall curve
pr_precision, pr_recall, _ = precision_recall_curve(y_true, y_prob)

plt.figure(figsize=(7, 6))
plt.plot(
    pr_recall,
    pr_precision,
    label=f"Hybrid Model (AP = {avg_precision:.3f})"
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUT_DIR / "precision_recall_curve.png", dpi=300)
plt.show()

# 5. Probability distribution
plt.figure(figsize=(8, 5))
plt.hist(
    y_prob[y_true == 0],
    bins=30,
    alpha=0.7,
    label="Benign URLs",
)
plt.hist(
    y_prob[y_true == 1],
    bins=30,
    alpha=0.7,
    label="Phishing URLs",
)
plt.axvline(0.5, linestyle="--", label="Threshold = 0.5")
plt.xlabel("Predicted Phishing Probability")
plt.ylabel("Number of URLs")
plt.title("Phishing Probability Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "probability_distribution.png", dpi=300)
plt.show()

print("Plots saved to:", OUT_DIR)
