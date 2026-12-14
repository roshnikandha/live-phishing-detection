
from pathlib import Path
from typing import Union

import joblib
import numpy as np


# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    ROOT_DIR
    / "model_training"
    / "url_tfidf_logreg_v1.joblib"
)


class PhishingModelService:
    """
    Inference service for the TF-IDF + Logistic Regression
    phishing URL classifier.

    Supports:
        - predict(urls)
        - predict_with_details(urls)
        - predict_proba(urls)

    Labels returned:
        phishing
        legitimate
    """

    def __init__(self, model_path: Union[str, Path] = MODEL_PATH):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"TF-IDF model artifact not found: {self.model_path}"
            )

        # Load saved vectorizer and classifier
        artifact = joblib.load(self.model_path)

        if "vectorizer" not in artifact or "model" not in artifact:
            raise ValueError(
                "Invalid model artifact. Expected keys: "
                "'vectorizer' and 'model'."
            )

        self.vectorizer = artifact["vectorizer"]
        self.clf = artifact["model"]

        self.classes = [
            str(label).lower()
            for label in self.clf.classes_
        ]

        if "phishing" not in self.classes:
            raise ValueError(
                f"Phishing class not found. Classes: {self.classes}"
            )

        if "benign" not in self.classes:
            raise ValueError(
                f"Benign class not found. Classes: {self.classes}"
            )

        self.phishing_index = self.classes.index("phishing")
        self.benign_index = self.classes.index("benign")

        # Integration metadata
        self.is_demo = False
        self.adaptive = False
        self.model_name = "TF-IDF + Logistic Regression"

        print(f"Loaded model: {self.model_name}")

    # -----------------------------------------------------
    # INPUT HANDLING
    # -----------------------------------------------------

    @staticmethod
    def _normalize_urls(urls):

        if isinstance(urls, str):
            urls = [urls]

        if not urls:
            return []

        normalized_urls = [
            str(url).strip()
            for url in urls
        ]

        if any(not url for url in normalized_urls):
            raise ValueError("URLs cannot be empty.")

        return normalized_urls

    # -----------------------------------------------------
    # PROBABILITY PREDICTION
    # -----------------------------------------------------

    def predict_proba(self, urls):

        urls = self._normalize_urls(urls)

        if not urls:
            return np.empty((0, 2))

        # Convert URL strings into TF-IDF feature vectors
        url_vectors = self.vectorizer.transform(urls)

        # Get class probabilities
        probabilities = self.clf.predict_proba(url_vectors)

        return probabilities

    # -----------------------------------------------------
    # CLASS PREDICTION
    # -----------------------------------------------------

    def predict(self, urls, features=None):

        urls = self._normalize_urls(urls)

        if not urls:
            return []

        probabilities = self.predict_proba(urls)

        predicted_indices = np.argmax(
            probabilities,
            axis=1
        )

        predictions = []

        for index in predicted_indices:

            predicted_class = self.classes[index]

            if predicted_class == "phishing":
                predictions.append("phishing")
            else:
                predictions.append("legitimate")

        return predictions

    # -----------------------------------------------------
    # DETAILED PREDICTIONS
    # -----------------------------------------------------

    def predict_with_details(self, urls, features=None):

        urls = self._normalize_urls(urls)

        if not urls:
            return []

        probabilities = self.predict_proba(urls)

        predicted_indices = np.argmax(
            probabilities,
            axis=1
        )

        results = []

        for i, url in enumerate(urls):

            predicted_class = self.classes[
                predicted_indices[i]
            ]

            prediction = (
                "phishing"
                if predicted_class == "phishing"
                else "legitimate"
            )

            confidence = float(
                np.max(probabilities[i])
            )

            phishing_probability = float(
                probabilities[i][self.phishing_index]
            )

            benign_probability = float(
                probabilities[i][self.benign_index]
            )

            # Fixed-size probability representation.
            # This is NOT a neural embedding.
            probability_embedding = [
                benign_probability,
                phishing_probability
            ]

            results.append({
                "url": url,
                "prediction": prediction,
                "confidence": confidence,
                "phishing_probability": phishing_probability,
                "benign_probability": benign_probability,
                "fused_embedding": probability_embedding,
            })

        return results
