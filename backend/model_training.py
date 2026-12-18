"""TF-IDF feature extraction and Scikit-learn model training (leakage-free)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def extract_tfidf_and_split(
    cleaned_texts: List[str],
    labels: List[str],
    max_features: int = 2500,
    ngram_max: int = 2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Split train/test BEFORE fitting TF-IDF to strictly prevent data leakage."""
    if len(cleaned_texts) < 10:
        raise ValueError("At least 10 valid labeled reviews are required for a reliable train/test split.")

    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2:
        raise ValueError("Both positive and negative reviews are required to train binary sentiment classifiers.")

    y = np.array([1 if lbl == "positive" else 0 for lbl in labels], dtype=int)
    min_class_count = int(min(np.sum(y == 0), np.sum(y == 1)))
    use_stratify = min_class_count >= 2
    stratify_target = y if use_stratify else None

    indices = np.arange(len(cleaned_texts))
    X_train_text, X_test_text, y_train, y_test, train_idx, test_idx = train_test_split(
        cleaned_texts,
        y,
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, ngram_max),
        min_df=1,
        sublinear_tf=True,
    )
    # Fit ONLY on training text; transform test text without refitting.
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    feature_names = vectorizer.get_feature_names_out().tolist()
    idf_values = vectorizer.idf_
    mean_tfidf = np.asarray(X_train.mean(axis=0)).ravel()
    top_indices = np.argsort(mean_tfidf)[::-1][:25]

    sample_features = [
        {
            "term": feature_names[int(i)],
            "idf": round(float(idf_values[int(i)]), 4),
            "meanWeight": round(float(mean_tfidf[int(i)]), 4),
        }
        for i in top_indices
    ]

    sample_rows = []
    preview_count = min(5, X_train.shape[0])
    for r in range(preview_count):
        row_vec = X_train.getrow(r)
        nz_idx = row_vec.indices
        nz_val = row_vec.data
        order = np.argsort(nz_val)[::-1][:6]
        sample_rows.append({
            "row": int(train_idx[r]) + 1,
            "sentiment": "positive" if int(y_train[r]) == 1 else "negative",
            "terms": [
                {"term": feature_names[int(nz_idx[k])], "weight": round(float(nz_val[k]), 4)}
                for k in order
            ],
        })

    return {
        "vectorizer": vectorizer,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "metadata": {
            "vocabularySize": len(feature_names),
            "maxFeatures": max_features,
            "ngramRange": f"(1, {ngram_max})",
            "trainMatrixShape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "testMatrixShape": [int(X_test.shape[0]), int(X_test.shape[1])],
            "trainSamples": int(X_train.shape[0]),
            "testSamples": int(X_test.shape[0]),
            "trainPositive": int(np.sum(y_train == 1)),
            "trainNegative": int(np.sum(y_train == 0)),
            "testPositive": int(np.sum(y_test == 1)),
            "testNegative": int(np.sum(y_test == 0)),
            "stratified": use_stratify,
            "testSize": test_size,
            "randomState": random_state,
            "sampleFeatures": sample_features,
            "sampleMatrixRows": sample_rows,
            "sparsityPct": round(
                (1.0 - (X_train.nnz / max(1, X_train.shape[0] * X_train.shape[1]))) * 100, 2
            ),
        },
    }


def train_models(
    X_train,
    y_train: np.ndarray,
    c_value: float = 1.0,
    alpha_value: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> Dict[str, object]:
    """Train Logistic Regression and Multinomial Naive Bayes on the TF-IDF training matrix."""
    lr = LogisticRegression(C=c_value, max_iter=max_iter, random_state=random_state)
    lr.fit(X_train, y_train)

    nb = MultinomialNB(alpha=alpha_value)
    nb.fit(X_train, y_train)

    trained_at = datetime.now(timezone.utc).isoformat()
    return {
        "logistic_regression": lr,
        "multinomial_nb": nb,
        "trained_at": trained_at,
        "configs": {
            "logistic_regression": {
                "name": "Logistic Regression",
                "C": c_value,
                "maxIter": max_iter,
                "randomState": random_state,
                "solver": "lbfgs",
            },
            "multinomial_nb": {
                "name": "Multinomial Naive Bayes",
                "alpha": alpha_value,
                "fitPrior": True,
            },
        },
    }
