"""ReviewSense AI — FastAPI Backend Server.

Run locally with:
    uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from dataset_handler import compute_dataset_summary, parse_csv_bytes
from evaluation import evaluate_model
from model_training import extract_tfidf_and_split, train_models
from prediction import predict_batch, predict_single
from preprocessing import preprocess_corpus

app = FastAPI(title="ReviewSense AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    def __init__(self) -> None:
        self.raw_df: Optional[pd.DataFrame] = None
        self.labeled_df: Optional[pd.DataFrame] = None
        self.dataset_summary: Optional[Dict[str, object]] = None
        self.cleaned_texts: Optional[List[str]] = None
        self.preprocess_result: Optional[Dict[str, object]] = None
        self.remove_stopwords: bool = True
        self.preserve_negations: bool = True
        self.tfidf_bundle: Optional[Dict[str, object]] = None
        self.trained_bundle: Optional[Dict[str, object]] = None
        self.evaluations: Optional[Dict[str, object]] = None
        self.selected_model: str = "logistic_regression"
        self.activity: List[Dict[str, str]] = []

    def log(self, action: str, detail: str) -> None:
        self.activity.insert(0, {
            "id": str(len(self.activity) + 1),
            "action": action,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self.activity = self.activity[:15]


STATE = AppState()


class DatasetConfigRequest(BaseModel):
    textColumn: str
    labelColumn: str
    labelMode: str = Field(pattern="^(sentiment|rating)$")
    ratingPositiveMin: float = 4.0
    ratingNegativeMax: float = 2.0
    neutralPolicy: str = Field(default="exclude", pattern="^(exclude|positive|negative)$")


class PreprocessRequest(BaseModel):
    removeStopwords: bool = True
    preserveNegations: bool = True


class TfidfRequest(BaseModel):
    maxFeatures: int = Field(default=2500, ge=100, le=20000)
    ngramMax: int = Field(default=2, ge=1, le=2)
    testSize: float = Field(default=0.2, ge=0.1, le=0.4)
    randomState: int = 42


class TrainRequest(BaseModel):
    cValue: float = Field(default=1.0, gt=0.01, le=100.0)
    alphaValue: float = Field(default=1.0, gt=0.01, le=100.0)
    maxIter: int = Field(default=1000, ge=100, le=5000)
    randomState: int = 42


class SelectModelRequest(BaseModel):
    modelKey: str = Field(pattern="^(logistic_regression|multinomial_nb)$")


class PredictRequest(BaseModel):
    text: str
    modelKey: Optional[str] = None


@app.get("/api/health")
def health():
    return {"status": "ok", "engine": "python-fastapi-sklearn"}


@app.get("/api/state")
def get_state():
    return {
        "dataset": STATE.dataset_summary,
        "preprocessing": STATE.preprocess_result["stats"] if STATE.preprocess_result else None,
        "tfidf": STATE.tfidf_bundle["metadata"] if STATE.tfidf_bundle else None,
        "training": {
            "trained": STATE.trained_bundle is not None,
            "trainedAt": STATE.trained_bundle["trained_at"] if STATE.trained_bundle else None,
            "configs": STATE.trained_bundle["configs"] if STATE.trained_bundle else None,
            "selectedModel": STATE.selected_model,
            "trainSamples": STATE.tfidf_bundle["metadata"]["trainSamples"] if STATE.tfidf_bundle else 0,
            "testSamples": STATE.tfidf_bundle["metadata"]["testSamples"] if STATE.tfidf_bundle else 0,
        },
        "evaluations": STATE.evaluations,
        "activity": STATE.activity,
        "engine": "Python FastAPI + Scikit-learn",
    }


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df = parse_csv_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    columns = list(df.columns)
    lower_map = {c.lower(): c for c in columns}
    text_col = next(
        (lower_map[k] for k in ["reviewtext", "review_text", "review", "text", "body", "comment"] if k in lower_map),
        columns[0],
    )
    label_col = next(
        (lower_map[k] for k in ["sentiment", "label", "polarity", "target"] if k in lower_map),
        next((lower_map[k] for k in ["rating", "score", "stars", "overall"] if k in lower_map), columns[min(1, len(columns) - 1)]),
    )
    mode = "rating" if label_col.lower() in {"rating", "score", "stars", "overall"} else "sentiment"

    STATE.raw_df = df
    STATE.cleaned_texts = None
    STATE.preprocess_result = None
    STATE.tfidf_bundle = None
    STATE.trained_bundle = None
    STATE.evaluations = None

    try:
        summary, labeled_df = compute_dataset_summary(df, file.filename, text_col, label_col, mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATE.dataset_summary = summary
    STATE.labeled_df = labeled_df
    STATE.log("Dataset uploaded", f"{file.filename} ({summary['totalRows']} rows, {summary['totalColumns']} columns)")

    return {"dataset": summary, "rows": labeled_df.head(20).to_dict(orient="records")}


@app.post("/api/dataset/configure")
def configure_dataset(req: DatasetConfigRequest):
    if STATE.raw_df is None or STATE.dataset_summary is None:
        raise HTTPException(status_code=400, detail="No dataset has been uploaded yet.")
    try:
        summary, labeled_df = compute_dataset_summary(
            STATE.raw_df,
            str(STATE.dataset_summary["filename"]),
            req.textColumn,
            req.labelColumn,
            req.labelMode,
            req.ratingPositiveMin,
            req.ratingNegativeMax,
            req.neutralPolicy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATE.dataset_summary = summary
    STATE.labeled_df = labeled_df
    STATE.cleaned_texts = None
    STATE.preprocess_result = None
    STATE.tfidf_bundle = None
    STATE.trained_bundle = None
    STATE.evaluations = None
    STATE.log("Columns configured", f"Text: {req.textColumn}, Target: {req.labelColumn} ({req.labelMode})")
    return {"dataset": summary}


@app.get("/api/dataset/rows")
def get_dataset_rows(
    search: str = Query(default=""),
    sentiment: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    pageSize: int = Query(default=20, ge=5, le=100),
):
    if STATE.labeled_df is None:
        return {"rows": [], "total": 0, "page": page, "pageSize": pageSize}

    df = STATE.labeled_df
    if sentiment in {"positive", "negative"}:
        df = df[df["sentiment"] == sentiment]
    if search.strip():
        mask = df["reviewText"].str.contains(search.strip(), case=False, na=False)
        df = df[mask]

    total = int(len(df))
    start = (page - 1) * pageSize
    slice_df = df.iloc[start : start + pageSize]
    return {"rows": slice_df.to_dict(orient="records"), "total": total, "page": page, "pageSize": pageSize}


@app.post("/api/preprocess")
def run_preprocess(req: PreprocessRequest):
    if STATE.labeled_df is None or STATE.labeled_df.empty:
        raise HTTPException(status_code=400, detail="Upload and configure a valid dataset first.")

    STATE.remove_stopwords = req.removeStopwords
    STATE.preserve_negations = req.preserveNegations
    result = preprocess_corpus(
        STATE.labeled_df["reviewText"].tolist(),
        remove_stopwords=req.removeStopwords,
        preserve_negations=req.preserveNegations,
    )
    STATE.cleaned_texts = result["cleaned_texts"]
    STATE.preprocess_result = result
    STATE.tfidf_bundle = None
    STATE.trained_bundle = None
    STATE.evaluations = None
    STATE.log("Text preprocessing complete", f"Processed {result['stats']['totalProcessed']} reviews")
    return {"stats": result["stats"], "comparisons": result["comparisons"]}


@app.post("/api/tfidf")
def run_tfidf(req: TfidfRequest):
    if STATE.cleaned_texts is None or STATE.labeled_df is None:
        raise HTTPException(status_code=400, detail="Run text preprocessing before extracting TF-IDF features.")
    try:
        bundle = extract_tfidf_and_split(
            STATE.cleaned_texts,
            STATE.labeled_df["sentiment"].tolist(),
            max_features=req.maxFeatures,
            ngram_max=req.ngramMax,
            test_size=req.testSize,
            random_state=req.randomState,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    STATE.tfidf_bundle = bundle
    STATE.trained_bundle = None
    STATE.evaluations = None
    STATE.log(
        "TF-IDF extracted",
        f"Vocabulary {bundle['metadata']['vocabularySize']} features ({bundle['metadata']['trainSamples']} train / {bundle['metadata']['testSamples']} test)",
    )
    return bundle["metadata"]


@app.post("/api/train")
def run_train(req: TrainRequest):
    if STATE.tfidf_bundle is None:
        raise HTTPException(status_code=400, detail="Extract TF-IDF features before training models.")

    trained = train_models(
        STATE.tfidf_bundle["X_train"],
        STATE.tfidf_bundle["y_train"],
        c_value=req.cValue,
        alpha_value=req.alphaValue,
        max_iter=req.maxIter,
        random_state=req.randomState,
    )
    STATE.trained_bundle = trained

    lr_eval = evaluate_model("Logistic Regression", trained["logistic_regression"], STATE.tfidf_bundle["X_test"], STATE.tfidf_bundle["y_test"])
    nb_eval = evaluate_model("Multinomial Naive Bayes", trained["multinomial_nb"], STATE.tfidf_bundle["X_test"], STATE.tfidf_bundle["y_test"])
    STATE.evaluations = {
        "logistic_regression": lr_eval,
        "multinomial_nb": nb_eval,
    }
    STATE.log(
        "Models trained",
        f"LR accuracy {lr_eval['accuracy'] * 100:.1f}% · NB accuracy {nb_eval['accuracy'] * 100:.1f}%",
    )
    return {
        "trained": True,
        "trainedAt": trained["trained_at"],
        "configs": trained["configs"],
        "selectedModel": STATE.selected_model,
        "evaluations": STATE.evaluations,
    }


@app.post("/api/model/select")
def select_model(req: SelectModelRequest):
    STATE.selected_model = req.modelKey
    return {"selectedModel": STATE.selected_model}


@app.post("/api/predict")
def predict_review(req: PredictRequest):
    if STATE.trained_bundle is None or STATE.tfidf_bundle is None:
        raise HTTPException(status_code=400, detail="Train the sentiment models before making predictions.")
    model_key = req.modelKey or STATE.selected_model
    if model_key not in {"logistic_regression", "multinomial_nb"}:
        raise HTTPException(status_code=400, detail="Invalid model selection.")
    try:
        return predict_single(
            req.text,
            model_key,
            STATE.trained_bundle[model_key],
            STATE.tfidf_bundle["vectorizer"],
            remove_stopwords=STATE.remove_stopwords,
            preserve_negations=STATE.preserve_negations,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict/batch")
async def predict_batch_csv(file: UploadFile = File(...), textColumn: str = Form(default=""), modelKey: str = Form(default="")):
    if STATE.trained_bundle is None or STATE.tfidf_bundle is None:
        raise HTTPException(status_code=400, detail="Train the sentiment models before running batch predictions.")
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df = parse_csv_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    col = textColumn.strip() if textColumn.strip() in df.columns else next(
        (c for c in df.columns if c.lower() in {"reviewtext", "review_text", "review", "text", "body", "comment"}),
        df.columns[0],
    )
    active_key = modelKey if modelKey in {"logistic_regression", "multinomial_nb"} else STATE.selected_model
    results = predict_batch(
        df[col].tolist(),
        active_key,
        STATE.trained_bundle[active_key],
        STATE.tfidf_bundle["vectorizer"],
        remove_stopwords=STATE.remove_stopwords,
        preserve_negations=STATE.preserve_negations,
    )
    STATE.log("Batch prediction complete", f"Scored {len(results)} rows from {file.filename}")
    return {"textColumn": col, "modelKey": active_key, "total": len(results), "results": results}


@app.get("/api/evaluation")
def get_evaluation():
    if STATE.evaluations is None:
        raise HTTPException(status_code=400, detail="Train the models first to compute evaluation metrics.")
    return STATE.evaluations


@app.get("/api/sample-csv")
def download_sample_csv():
    sample = (
        "reviewText,rating,sentiment\n"
        '"The build quality is solid and battery lasts all week.",5,positive\n'
        '"Stopped working after three days and support never replied.",1,negative\n'
    )
    return StreamingResponse(
        io.StringIO(sample),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sample_reviews_format.csv"'},
    )
