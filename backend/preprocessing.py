"""Text preprocessing pipeline using NLTK and regular expressions."""

from __future__ import annotations

import html
import re
from typing import Dict, List, Set

import nltk

try:
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.tokenize import word_tokenize

    try:
        STOP_WORDS: Set[str] = set(nltk_stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOP_WORDS = set(nltk_stopwords.words("english"))

    try:
        word_tokenize("check")
        _HAS_PUNKT = True
    except LookupError:
        try:
            nltk.download("punkt_tab", quiet=True)
            _HAS_PUNKT = True
        except Exception:
            try:
                nltk.download("punkt", quiet=True)
                _HAS_PUNKT = True
            except Exception:
                _HAS_PUNKT = False
except Exception:
    _HAS_PUNKT = False
    STOP_WORDS = {
        "a", "an", "the", "and", "or", "but", "if", "while", "with", "about",
        "against", "between", "into", "through", "during", "before", "after",
        "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
        "over", "under", "again", "further", "then", "once", "here", "there",
        "when", "where", "why", "how", "all", "any", "both", "each", "few",
        "more", "most", "other", "some", "such", "own", "same", "so", "than",
        "too", "very", "s", "t", "can", "will", "just", "don", "should", "now",
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "as", "until", "of", "at", "by", "for",
    }

# Preserve negation words because they carry critical sentiment signal.
NEGATION_WORDS = {"no", "nor", "not", "never", "neither", "nobody", "nothing", "nowhere"}
EFFECTIVE_STOP_WORDS = STOP_WORDS - NEGATION_WORDS

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
WHITESPACE_RE = re.compile(r"\s+")

PREPROCESSING_STEPS = [
    "Missing value handling",
    "HTML tag & entity removal",
    "Lowercase conversion",
    "URL & special character removal",
    "Extra whitespace normalization",
    "Tokenization",
    "Stopword removal (negations preserved)",
    "Cleaned text assembly for TF-IDF",
]


def clean_text(raw_text: object, remove_stopwords: bool = True, preserve_negations: bool = True) -> Dict[str, object]:
    """Apply the full NLP cleaning pipeline to a single review string."""
    if raw_text is None:
        original = ""
    else:
        original = str(raw_text)
        if original.strip().lower() in {"nan", "none", "null"}:
            original = ""

    original_words = [w for w in WHITESPACE_RE.split(original.strip()) if w]
    text = html.unescape(original)
    text = HTML_TAG_RE.sub(" ", text)
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()

    if _HAS_PUNKT and text:
        try:
            tokens: List[str] = word_tokenize(text)
        except Exception:
            tokens = text.split(" ") if text else []
    else:
        tokens = text.split(" ") if text else []

    active_stops = EFFECTIVE_STOP_WORDS if preserve_negations else STOP_WORDS
    if remove_stopwords:
        filtered = [t for t in tokens if len(t) > 1 and t not in active_stops]
    else:
        filtered = [t for t in tokens if len(t) > 1]

    cleaned = " ".join(filtered)
    return {
        "original": original,
        "cleaned": cleaned,
        "tokens": filtered,
        "words_before": len(original_words),
        "words_after": len(filtered),
    }


def preprocess_corpus(
    texts: List[object],
    remove_stopwords: bool = True,
    preserve_negations: bool = True,
) -> Dict[str, object]:
    """Preprocess a batch of reviews and return cleaned texts plus summary metrics."""
    cleaned_texts: List[str] = []
    comparisons: List[Dict[str, object]] = []
    total_words_before = 0
    total_words_after = 0
    empty_after_cleaning = 0

    for idx, item in enumerate(texts):
        res = clean_text(item, remove_stopwords=remove_stopwords, preserve_negations=preserve_negations)
        cleaned_texts.append(str(res["cleaned"]))
        total_words_before += int(res["words_before"])
        total_words_after += int(res["words_after"])
        if not res["cleaned"]:
            empty_after_cleaning += 1
        if idx < 25:
            comparisons.append({
                "index": idx,
                "original": res["original"],
                "cleaned": res["cleaned"],
                "wordsBefore": res["words_before"],
                "wordsAfter": res["words_after"],
                "removedCount": int(res["words_before"]) - int(res["words_after"]),
            })

    reduction_pct = (
        round(((total_words_before - total_words_after) / total_words_before) * 100, 1)
        if total_words_before > 0
        else 0.0
    )

    return {
        "cleaned_texts": cleaned_texts,
        "comparisons": comparisons,
        "stats": {
            "totalProcessed": len(texts),
            "totalWordsBefore": total_words_before,
            "totalWordsAfter": total_words_after,
            "avgWordsBefore": round(total_words_before / len(texts), 1) if texts else 0.0,
            "avgWordsAfter": round(total_words_after / len(texts), 1) if texts else 0.0,
            "reductionPct": reduction_pct,
            "emptyAfterCleaning": empty_after_cleaning,
            "steps": PREPROCESSING_STEPS,
            "removeStopwords": remove_stopwords,
            "preserveNegations": preserve_negations,
        },
    }
