"""
Two ways to turn resume text into numeric features:

1. TF-IDF        - classic, fast, interpretable bag-of-words approach.
2. Sentence      - a local sentence-transformer model (MiniLM) that
   Embeddings      captures semantic meaning, not just word overlap.

train.py trains models on both and picks whichever combination scores best.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import TFIDF_MAX_FEATURES, SENTENCE_TRANSFORMER_MODEL


def build_tfidf_features(train_texts, test_texts=None):
    """Fit a TF-IDF vectorizer on train_texts, transform both sets."""
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts) if test_texts is not None else None
    return X_train, X_test, vectorizer


_sentence_model_cache = None


def _get_sentence_model():
    """Lazy-load the sentence-transformer model (it's a slow import/download)."""
    global _sentence_model_cache
    if _sentence_model_cache is None:
        from sentence_transformers import SentenceTransformer
        _sentence_model_cache = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
    return _sentence_model_cache


def build_sentence_embeddings(train_texts, test_texts=None):
    """
    Encode text using a local MiniLM sentence-transformer model.
    Runs fully offline once the model weights are cached locally.
    """
    model = _get_sentence_model()
    X_train = model.encode(list(train_texts), show_progress_bar=True, batch_size=32)
    X_test = None
    if test_texts is not None:
        X_test = model.encode(list(test_texts), show_progress_bar=True, batch_size=32)
    return X_train, X_test, model


def embed_single_text(text: str):
    """Used at prediction time to embed a single resume with the sentence model."""
    model = _get_sentence_model()
    return model.encode([text])
