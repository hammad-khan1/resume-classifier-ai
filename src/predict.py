"""
Loads the trained model (whichever combo train.py decided was best) and
runs predictions on new resume text, returning top-3 categories with
confidence scores.
"""

import joblib
import numpy as np

from src.config import (
    BEST_MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH, METADATA_PATH,
)
from src.preprocessing import clean_text
from src.feature_extraction import embed_single_text


class ResumeClassifier:
    """Small wrapper so app.py doesn't need to know feature-type details."""

    def __init__(self):
        self.model = joblib.load(BEST_MODEL_PATH)
        self.label_encoder = joblib.load(LABEL_ENCODER_PATH)
        self.metadata = joblib.load(METADATA_PATH)
        self.feature_type = self.metadata["feature_type"]

        if self.feature_type == "TF-IDF":
            self.vectorizer = joblib.load(VECTORIZER_PATH)
        else:
            self.vectorizer = None  # sentence embeddings are computed on the fly

    def _vectorize(self, text: str):
        cleaned = clean_text(text)
        if self.feature_type == "TF-IDF":
            return self.vectorizer.transform([cleaned])
        else:
            return embed_single_text(cleaned)

    def predict_top_k(self, text: str, k: int = 3) -> list:
        """Returns a list of (category, confidence_percent) tuples, sorted descending."""
        X = self._vectorize(text)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
        else:
            # Fallback for models without predict_proba - use decision_function if available
            scores = self.model.decision_function(X)[0]
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()

        top_indices = np.argsort(probs)[::-1][:k]
        categories = self.label_encoder.inverse_transform(top_indices)
        confidences = probs[top_indices] * 100

        return list(zip(categories, confidences))

    def get_metadata(self) -> dict:
        return self.metadata


# Singleton pattern so Streamlit doesn't reload the model on every rerun
_classifier_instance = None


def get_classifier() -> ResumeClassifier:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = ResumeClassifier()
    return _classifier_instance
