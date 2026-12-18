"""Single and batch sentiment prediction using trained Scikit-learn classifiers."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from preprocessing import clean_text


def _explain_prediction(model_key: str, model, vectorizer, vector, predicted_label: int) -> List[Dict[str, object]]:
    """Return top contributing TF-IDF terms based on real model weights/log-probabilities."""
    feature_names = vectorizer.get_feature_names_out()
    nz_indices = vector.indices
    nz_values = vector.data
    if len(nz_indices) == 0:
        return []

    contributions = []
    if model_key == "logistic_regression":
        coefs = model.coef_[0]
        for idx, val in zip(nz_indices, nz_values):
            score = float(coefs[idx] * val)
            contributions.append({
                "term": str(feature_names[idx]),
                "contribution": round(score, 4),
                "direction": "positive" if score >= 0 else "negative",
            })
    else:
        log_pos = model.feature_log_prob_[1]
        log_neg = model.feature_log_prob_[0]
        for idx, val in zip(nz_indices, nz_values):
            score = float((log_pos[idx] - log_neg[idx]) * val)
            contributions.append({
                "term": str(feature_names[idx]),
                "contribution": round(score, 4),
                "direction": "positive" if score >= 0 else "negative",
            })

    contributions.sort(key=lambda x: abs(float(x["contribution"])), reverse=True)
    return contributions[:6]


def predict_single(
    text: str,
    model_key: str,
    model,
    vectorizer,
    remove_stopwords: bool = True,
    preserve_negations: bool = True,
) -> Dict[str, object]:
    """Run preprocessing, TF-IDF transform, and classifier inference for one review."""
    if not text or not text.strip():
        raise ValueError("Please enter a product review before predicting sentiment.")

    prep = clean_text(text, remove_stopwords=remove_stopwords, preserve_negations=preserve_negations)
    cleaned = str(prep["cleaned"])
    if not cleaned:
        raise ValueError("No meaningful words remained after text preprocessing. Try a longer review.")

    vec = vectorizer.transform([cleaned])
    pred = int(model.predict(vec)[0])
    proba = model.predict_proba(vec)[0]
    neg_prob = float(proba[0])
    pos_prob = float(proba[1])
    confidence = pos_prob if pred == 1 else neg_prob

    contributions = _explain_prediction(model_key, model, vectorizer, vec, pred)
    top_terms = [c["term"] for c in contributions[:3]]

    if top_terms:
        direction_word = "positive" if pred == 1 else "negative"
        explanation = (
            f"Classified as {direction_word} ({confidence * 100:.1f}% probability) primarily driven by "
            f"weighted terms: {', '.join(top_terms)}."
        )
    else:
        explanation = (
            f"None of the cleaned tokens matched the training vocabulary; prediction reflects the learned class prior."
        )

    return {
        "originalText": text,
        "cleanedText": cleaned,
        "sentiment": "positive" if pred == 1 else "negative",
        "confidence": round(confidence, 4),
        "positiveProbability": round(pos_prob, 4),
        "negativeProbability": round(neg_prob, 4),
        "modelUsed": "Logistic Regression" if model_key == "logistic_regression" else "Multinomial Naive Bayes",
        "modelKey": model_key,
        "explanation": explanation,
        "topTerms": contributions,
    }


def predict_batch(
    texts: List[str],
    model_key: str,
    model,
    vectorizer,
    remove_stopwords: bool = True,
    preserve_negations: bool = True,
) -> List[Dict[str, object]]:
    """Generate predictions for a list of uploaded review strings."""
    results: List[Dict[str, object]] = []
    for idx, text in enumerate(texts):
        if text is None or not str(text).strip():
            continue
        raw = str(text).strip()
        prep = clean_text(raw, remove_stopwords=remove_stopwords, preserve_negations=preserve_negations)
        cleaned = str(prep["cleaned"])
        if not cleaned:
            results.append({
                "rowIndex": idx + 1,
                "reviewText": raw,
                "cleanedText": "",
                "sentiment": "skipped",
                "confidence": 0.0,
                "positiveProbability": 0.0,
                "negativeProbability": 0.0,
            })
            continue

        vec = vectorizer.transform([cleaned])
        pred = int(model.predict(vec)[0])
        proba = model.predict_proba(vec)[0]
        pos_prob = float(proba[1])
        neg_prob = float(proba[0])
        conf = pos_prob if pred == 1 else neg_prob

        results.append({
            "rowIndex": idx + 1,
            "reviewText": raw,
            "cleanedText": cleaned,
            "sentiment": "positive" if pred == 1 else "negative",
            "confidence": round(conf, 4),
            "positiveProbability": round(pos_prob, 4),
            "negativeProbability": round(neg_prob, 4),
        })
    return results
