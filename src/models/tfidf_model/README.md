
# TF-IDF + Logistic Regression Phishing Detection Model

## Overview

This module provides inference functionality for the URL phishing detection model.

Model:
- Character-level TF-IDF Vectorizer (3–5 character n-grams)
- Logistic Regression classifier
- Binary classification: phishing / benign

Model artifact:
`model_training/url_tfidf_logreg_v1.joblib`

Service:
`src/models/tfidf_model/service.py`

## Installation Requirements

Install dependencies in the project virtual environment:

```bash
pip install scikit-learn joblib numpy
```

## Usage

```python
from src.models.tfidf_model.service import PhishingModelService

service = PhishingModelService()

urls = [
    "https://example.com",
    "http://suspicious-login.example"
]

predictions = service.predict(urls)

print(predictions)
```

Expected output format:

```python
["legitimate", "phishing"]
```

Note: Actual predictions depend on the model.

## Detailed Predictions

```python
results = service.predict_with_details(urls)

for result in results:
    print(result)
```

Each result contains:

- url
- prediction
- confidence
- phishing_probability
- benign_probability
- fused_embedding

## Integration Interface

The service exposes:

```python
service.predict(urls)
service.predict_with_details(urls)
service.predict_proba(urls)
```

The `features` argument in `predict()` and `predict_with_details()` is accepted for compatibility with the existing project interface. TF-IDF features are generated internally from the URL strings.

## Dashboard Integration

Import the service:

```python
from src.models.tfidf_model.service import PhishingModelService
```

Initialize:

```python
model_service = PhishingModelService()
```

For batch prediction:

```python
predictions = model_service.predict(urls)
```

For detailed results:

```python
results = model_service.predict_with_details(urls)
```

## Important Notes

- The model artifact must be present at the specified path.
- This module performs inference only. It does not train or fine-tune the classifier.
- The `fused_embedding` field is a two-dimensional probability representation, not a neural embedding.
- The reported 92.09% consolidated-dataset accuracy is provisional because benign_candidate labels are unverified.
- A sanity check classified Google as phishing. Further validation and calibration are needed before deployment.
