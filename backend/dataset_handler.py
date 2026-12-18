"""CSV dataset validation, inspection, mapping, and filtering using Pandas."""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import pandas as pd

POSITIVE_LABELS = {"positive", "pos", "1", "true", "yes", "good", "satisfied"}
NEGATIVE_LABELS = {"negative", "neg", "0", "false", "no", "bad", "unsatisfied"}


def parse_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Safely load uploaded CSV bytes with UTF-8 / Latin-1 fallback."""
    if not file_bytes or not file_bytes.strip():
        raise ValueError("The uploaded file is empty. Please choose a valid CSV dataset.")
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")

    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        raise ValueError(f"Could not parse the CSV file. Check delimiter and quoting ({exc}).") from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("The CSV file contains no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_sentiment_value(
    value: object,
    mode: str,
    rating_positive_min: float = 4.0,
    rating_negative_max: float = 2.0,
    neutral_policy: str = "exclude",
) -> Optional[str]:
    """Map a label or numeric rating into 'positive', 'negative', or None (excluded)."""
    if pd.isna(value):
        return None

    if mode == "rating":
        try:
            num = float(str(value).strip())
        except ValueError:
            return None
        if num >= rating_positive_min:
            return "positive"
        if num <= rating_negative_max:
            return "negative"
        if neutral_policy == "positive":
            return "positive"
        if neutral_policy == "negative":
            return "negative"
        return None

    raw = str(value).strip().lower()
    if raw in POSITIVE_LABELS:
        return "positive"
    if raw in NEGATIVE_LABELS:
        return "negative"
    return None


def compute_dataset_summary(
    df: pd.DataFrame,
    filename: str,
    text_column: str,
    label_column: str,
    label_mode: str,
    rating_positive_min: float = 4.0,
    rating_negative_max: float = 2.0,
    neutral_policy: str = "exclude",
) -> Tuple[Dict[str, object], pd.DataFrame]:
    """Validate selected columns, compute quality stats, and return labeled dataframe."""
    if text_column not in df.columns:
        raise ValueError(f"Review text column '{text_column}' was not found in the dataset.")
    if label_column not in df.columns:
        raise ValueError(f"Sentiment/rating column '{label_column}' was not found in the dataset.")

    total_rows = int(len(df))
    total_columns = int(len(df.columns))
    missing_values_total = int(df.isna().sum().sum())
    missing_by_column = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())

    labeled_rows: List[Dict[str, object]] = []
    positive_count = 0
    negative_count = 0
    excluded_count = 0

    for idx, row in df.iterrows():
        raw_text = row[text_column]
        text_str = "" if pd.isna(raw_text) else str(raw_text).strip()
        sentiment = normalize_sentiment_value(
            row[label_column],
            mode=label_mode,
            rating_positive_min=rating_positive_min,
            rating_negative_max=rating_negative_max,
            neutral_policy=neutral_policy,
        )
        if not text_str or sentiment is None:
            excluded_count += 1
            continue

        if sentiment == "positive":
            positive_count += 1
        else:
            negative_count += 1

        labeled_rows.append({
            "rowIndex": int(idx) + 1,
            "reviewText": text_str,
            "rawLabel": "" if pd.isna(row[label_column]) else str(row[label_column]),
            "sentiment": sentiment,
        })

    labeled_df = pd.DataFrame(labeled_rows)
    valid_count = len(labeled_rows)

    summary = {
        "filename": filename,
        "totalRows": total_rows,
        "totalColumns": total_columns,
        "columns": list(df.columns),
        "textColumn": text_column,
        "labelColumn": label_column,
        "labelMode": label_mode,
        "ratingPositiveMin": rating_positive_min,
        "ratingNegativeMax": rating_negative_max,
        "neutralPolicy": neutral_policy,
        "missingValuesTotal": missing_values_total,
        "missingByColumn": missing_by_column,
        "duplicateRows": duplicate_rows,
        "validLabeledRows": valid_count,
        "excludedRows": excluded_count,
        "positiveCount": positive_count,
        "negativeCount": negative_count,
        "positivePct": round((positive_count / valid_count) * 100, 1) if valid_count > 0 else 0.0,
        "negativePct": round((negative_count / valid_count) * 100, 1) if valid_count > 0 else 0.0,
    }
    return summary, labeled_df
