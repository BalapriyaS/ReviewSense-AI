"""Model evaluation metrics calculated on the held-out test dataset."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model_name: str, model, X_test, y_test: np.ndarray) -> Dict[str, object]:
    """Compute genuine test-set accuracy, precision, recall, F1, confusion matrix, and report."""
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "name": model_name,
        "testSamples": int(len(y_test)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1Score": round(f1, 4),
        "confusionMatrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classificationReport": {
            "negative": {
                "precision": round(float(report_dict["negative"]["precision"]), 4),
                "recall": round(float(report_dict["negative"]["recall"]), 4),
                "f1Score": round(float(report_dict["negative"]["f1-score"]), 4),
                "support": int(report_dict["negative"]["support"]),
            },
            "positive": {
                "precision": round(float(report_dict["positive"]["precision"]), 4),
                "recall": round(float(report_dict["positive"]["recall"]), 4),
                "f1Score": round(float(report_dict["positive"]["f1-score"]), 4),
                "support": int(report_dict["positive"]["support"]),
            },
            "macroAvg": {
                "precision": round(float(report_dict["macro avg"]["precision"]), 4),
                "recall": round(float(report_dict["macro avg"]["recall"]), 4),
                "f1Score": round(float(report_dict["macro avg"]["f1-score"]), 4),
                "support": int(report_dict["macro avg"]["support"]),
            },
            "weightedAvg": {
                "precision": round(float(report_dict["weighted avg"]["precision"]), 4),
                "recall": round(float(report_dict["weighted avg"]["recall"]), 4),
                "f1Score": round(float(report_dict["weighted avg"]["f1-score"]), 4),
                "support": int(report_dict["weighted avg"]["support"]),
            },
        },
    }
