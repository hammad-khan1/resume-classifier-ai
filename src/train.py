"""
Training pipeline for the Resume Classifier.

What this does, step by step:
1. Load Resume.csv and clean the resume text.
2. Split into train/test sets.
3. Build TWO kinds of features: TF-IDF and Sentence Embeddings.
4. Train several classical ML models on each feature type.
5. Score everything with accuracy + F1, print a comparison table.
6. Save whichever (feature_type, model) combo scored best, so
   predict.py / the Streamlit app can load it later.

Run with:  python -m src.train
"""

import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from src.config import (
    RAW_CSV_PATH, MODELS_DIR, BEST_MODEL_PATH, VECTORIZER_PATH,
    LABEL_ENCODER_PATH, METADATA_PATH, TEST_SIZE, RANDOM_STATE,
)
from src.preprocessing import clean_text
from src.feature_extraction import build_tfidf_features, build_sentence_embeddings

import os
os.makedirs(MODELS_DIR, exist_ok=True)


def get_models_for_tfidf():
    """Models that work well/directly with sparse non-negative TF-IDF features."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(kernel="linear", probability=True),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE),
    }


def get_models_for_embeddings():
    """Same idea but for dense sentence-embedding features (GaussianNB instead of Multinomial)."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "SVM": SVC(kernel="rbf", probability=True),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_STATE),
    }


def train_and_evaluate(models, X_train, X_test, y_train, y_test, feature_type):
    """Train each model, return a list of result dicts."""
    results = []
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        elapsed = time.time() - start
        results.append({
            "feature_type": feature_type,
            "model_name": name,
            "model": model,
            "accuracy": acc,
            "f1_score": f1,
            "train_time_sec": round(elapsed, 2),
        })
        print(f"  [{feature_type}] {name:<22} acc={acc:.4f}  f1={f1:.4f}  ({elapsed:.1f}s)")
    return results


def main():
    print("Loading data...")
    df = pd.read_csv(RAW_CSV_PATH)
    df["clean_text"] = df["Resume_str"].apply(clean_text)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Category"])

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_text"], y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    all_results = []

    # --- TF-IDF features ---
    print("\nBuilding TF-IDF features...")
    X_train_tfidf, X_test_tfidf, tfidf_vectorizer = build_tfidf_features(X_train_text, X_test_text)
    print("Training models on TF-IDF features...")
    all_results += train_and_evaluate(
        get_models_for_tfidf(), X_train_tfidf, X_test_tfidf, y_train, y_test, "TF-IDF"
    )

    # --- Sentence Embedding features ---
    print("\nBuilding Sentence Embedding features (this downloads the model once, then runs offline)...")
    X_train_emb, X_test_emb, _ = build_sentence_embeddings(X_train_text, X_test_text)
    print("Training models on Sentence Embedding features...")
    all_results += train_and_evaluate(
        get_models_for_embeddings(), X_train_emb, X_test_emb, y_train, y_test, "Sentence-Embeddings"
    )

    # --- Pick the best combo (by F1 score) ---
    best = max(all_results, key=lambda r: r["f1_score"])
    print("\n" + "=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)
    for r in sorted(all_results, key=lambda r: -r["f1_score"]):
        marker = "  <-- BEST" if r is best else ""
        print(f"{r['feature_type']:<20} {r['model_name']:<22} acc={r['accuracy']:.4f}  f1={r['f1_score']:.4f}{marker}")

    print(f"\nBest combo: {best['feature_type']} + {best['model_name']} (F1={best['f1_score']:.4f})")

    # --- Save the winning model + whatever vectorizer/embedder it needs ---
    joblib.dump(best["model"], BEST_MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    if best["feature_type"] == "TF-IDF":
        joblib.dump(tfidf_vectorizer, VECTORIZER_PATH)
    else:
        # Sentence-transformer model itself is loaded lazily by name in feature_extraction.py,
        # so there's nothing extra to pickle here - we just record which feature type was used.
        joblib.dump(None, VECTORIZER_PATH)

    metadata = {
        "feature_type": best["feature_type"],
        "model_name": best["model_name"],
        "accuracy": best["accuracy"],
        "f1_score": best["f1_score"],
        "categories": list(label_encoder.classes_),
        "comparison_table": [
            {k: v for k, v in r.items() if k != "model"} for r in all_results
        ],
    }
    joblib.dump(metadata, METADATA_PATH)

    print(f"\nSaved model to {BEST_MODEL_PATH}")
    print(f"Saved metadata to {METADATA_PATH}")
    print("Training complete!")


if __name__ == "__main__":
    main()
