import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import joblib
import tldextract

from keras import layers
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.main import preprocess_url

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "data/processed/balanced_evaluation_dataset.csv"
MODEL_PATH = ROOT / "model_training/hybrid_full_v2_seed42_v1.keras"
SCALER_PATH = ROOT / "model_training/feature_scaler_v1.joblib"
TLD_PATH = ROOT / "model_training/tld_encoder_v1.json"

OUTPUT_DIR = ROOT / "data/processed/predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@keras.utils.register_keras_serializable(package="phish")
class AttnPool(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.supports_masking = True

    def build(self, input_shape):
        d = int(input_shape[-1])
        self.proj = layers.Dense(d, activation="tanh")
        self.score = layers.Dense(1, use_bias=False)
        self.proj.build(input_shape)
        self.score.build(tuple(input_shape[:-1]) + (d,))
        super().build(input_shape)

    def call(self, x, mask=None):
        scores = tf.squeeze(self.score(self.proj(x)), axis=-1)

        if mask is not None:
            scores += (
                1.0 - tf.cast(mask, scores.dtype)
            ) * -1e9

        weights = tf.nn.softmax(scores, axis=-1)
        return tf.reduce_sum(x * weights[..., None], axis=1)

    def compute_mask(self, inputs, mask=None):
        return None


print("Loading model and artifacts...")

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "AttnPool": AttnPool,
        "phish>AttnPool": AttnPool,
    },
    compile=False,
)

scaler = joblib.load(SCALER_PATH)

with open(TLD_PATH, "r", encoding="utf-8") as f:
    tld_metadata = json.load(f)

top_tlds = tld_metadata["top"]
train_counts = tld_metadata["train_counts"]
log_freq_mean = tld_metadata["log_freq_mean"]
log_freq_std = tld_metadata["log_freq_std"]
tld_clip = tld_metadata["clip"]

feature_names = list(scaler.feature_names_in_)

df = pd.read_csv(TEST_PATH)
df["url"] = df["url"].astype(str).str.strip()

print("Test rows:", len(df))
print("Ground truth labels:", df["label"].value_counts().to_dict())


def get_tld(url):
    return tldextract.extract(url).suffix.lower()


def build_structural_features(feature_dict, url):
    numerical_values = [
        feature_dict[name] for name in feature_names
    ]

    numerical_df = pd.DataFrame(
        [numerical_values],
        columns=feature_names,
    )

    scaled_numerical = scaler.transform(numerical_df)
    scaled_numerical = np.clip(
        scaled_numerical, -5.0, 5.0
    )

    tld = get_tld(url)
    count = train_counts.get(tld, 0)
    log_freq = np.log1p(count)

    tld_frequency_z = (
        (log_freq - log_freq_mean) / log_freq_std
    )

    tld_frequency_z = np.clip(
        tld_frequency_z, -tld_clip, tld_clip
    )

    tld_onehot = np.zeros(
        len(top_tlds), dtype=np.float32
    )

    if tld in top_tlds:
        tld_onehot[top_tlds.index(tld)] = 1.0

    structural = np.concatenate([
        scaled_numerical[0],
        np.array([tld_frequency_z], dtype=np.float32),
        tld_onehot,
    ])

    return structural.astype(np.float32)


char_sequences = []
structural_features = []
valid_indices = []
errors = []

print("\nExtracting features...")

for idx, row in df.iterrows():
    try:
        result = preprocess_url(row["url"])

        char_sequence = np.asarray(
            result["char_sequence"], dtype=np.float32
        ).reshape(-1)

        structural = build_structural_features(
            result["features"], row["url"]
        )

        if char_sequence.shape[0] != 128:
            raise ValueError(
                f"Expected char sequence length 128, got {char_sequence.shape}"
            )

        if structural.shape[0] != 66:
            raise ValueError(
                f"Expected 66 structural features, got {structural.shape}"
            )

        char_sequences.append(char_sequence)
        structural_features.append(structural)
        valid_indices.append(idx)

    except Exception as e:
        errors.append({
            "url": row["url"],
            "error": str(e),
        })

print("Valid rows:", len(valid_indices))
print("Failed rows:", len(errors))

if not valid_indices:
    raise RuntimeError("No valid URLs were available for evaluation.")

char_array = np.asarray(char_sequences, dtype=np.float32)
structural_array = np.asarray(
    structural_features, dtype=np.float32
)

print("\nRunning predictions...")

output = model(
    {
        "url_chars": char_array,
        "struct_features": structural_array,
    },
    training=False,
)

probabilities = np.asarray(output).reshape(-1)

results = df.iloc[valid_indices].copy()
results["phishing_probability"] = probabilities
results["predicted_label"] = np.where(
    probabilities >= 0.5,
    "phishing",
    "benign",
)

# Ground truth normalization
results["true_label"] = (
    results["label"].astype(str).str.lower().str.strip()
)

y_true = results["true_label"]
y_pred = results["predicted_label"]

print("\n" + "=" * 55)
print("EVALUATION RESULTS — BALANCED DATASET")
print("=" * 55)

print("Sample size:", len(results))
print("Ground truth distribution:")
print(y_true.value_counts())

print("\nPredicted distribution:")
print(y_pred.value_counts())

print("\nAccuracy:", round(accuracy_score(y_true, y_pred), 4))
print(
    "Precision:",
    round(precision_score(y_true, y_pred, pos_label="phishing", zero_division=0), 4)
)
print(
    "Recall:",
    round(recall_score(y_true, y_pred, pos_label="phishing", zero_division=0), 4)
)
print(
    "F1-score:",
    round(f1_score(y_true, y_pred, pos_label="phishing", zero_division=0), 4)
)

print("\nConfusion Matrix")
print("Order: benign, phishing")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=["benign", "phishing"],
))

print("\nClassification Report")
print(classification_report(
    y_true,
    y_pred,
    labels=["benign", "phishing"],
    zero_division=0,
))

print("\nPer-URL results:")
print(
    results[
        ["url", "true_label", "phishing_probability", "predicted_label"]
    ].to_string(index=False)
)

output_csv = OUTPUT_DIR / "balanced_evaluation_results.csv"
results.to_csv(output_csv, index=False)

if errors:
    error_csv = OUTPUT_DIR / "balanced_evaluation_errors.csv"
    pd.DataFrame(errors).to_csv(error_csv, index=False)
    print("\nErrors saved to:", error_csv)

print("\nResults saved to:", output_csv)

print("\nIMPORTANT:")
print("Labels are proxy labels derived from Tranco and verified phishing feeds.")
print("Results should be treated as diagnostic, not definitive benchmark metrics.")
print("=" * 55)
