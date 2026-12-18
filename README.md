# ReviewSense AI — Amazon Product Review Sentiment Analysis

**Turning Customer Feedback into Meaningful Insights.**

ReviewSense AI is an end-to-end machine learning web application that classifies Amazon product reviews as **Positive** or **Negative** using Natural Language Processing (NLP), TF-IDF feature extraction, Logistic Regression, and Multinomial Naive Bayes.

---

## Problem Statement

Online shopping platforms receive thousands of customer reviews every day. Manually reading and categorizing these opinions is slow, inconsistent, and difficult to scale. ReviewSense AI automates sentiment classification using a transparent, reproducible machine learning pipeline.

## Objectives

1. Ingest and validate real Amazon product review datasets in CSV format.
2. Clean raw review text through a reproducible NLP preprocessing pipeline.
3. Convert cleaned text into numerical feature vectors using TF-IDF **after** splitting train and test sets (preventing data leakage).
4. Train and store both **Logistic Regression** and **Multinomial Naive Bayes** classifiers.
5. Generate real single-review and batch CSV sentiment predictions with probability confidence scores and term-level explanations.
6. Evaluate both models on held-out test data using Accuracy, Precision, Recall, F1-score, confusion matrices, and classification reports.

## Key Features

- **Overview Dashboard**: Live counts, sentiment distribution chart, workflow progress, current model status, and recent activity.
- **Dataset Explorer**: Drag-and-drop CSV upload, missing value and duplicate audits, column mapping, configurable rating-to-sentiment conversion (e.g., 4–5 Positive, 1–2 Negative, 3 Excluded/Mapped), and searchable/filterable preview table.
- **Text Preprocessing**: Lowercasing, HTML entity/tag stripping, URL and special character removal, whitespace normalization, tokenization, and stopword removal (with optional negation preservation), plus side-by-side before/after comparison.
- **TF-IDF Feature Extraction**: Configurable `max_features`, n-gram range, train/test split ratio, and `random_state`; displays vocabulary size, matrix dimensions, sparsity, and sample weighted feature rows.
- **Model Training**: Trains both Logistic Regression and Multinomial Naive Bayes using an 80:20 stratified split by default. Allows hyperparameter tuning and active model selection.
- **Sentiment Prediction**: Single-review prediction with probability breakdown and term contribution weights, plus batch CSV prediction with downloadable results CSV.
- **Model Evaluation**: Held-out test metrics (Accuracy, Precision, Recall, F1-score), interactive confusion matrices, full classification reports, and side-by-side comparison charts.

## Technology Stack

- **Frontend**: React, TypeScript, Tailwind CSS, Lucide React, Recharts, PapaParse
- **Backend (Python)**: FastAPI, Uvicorn, Pydantic, Pandas, NumPy, Scikit-learn, NLTK, Joblib
- **Live Preview Runtime**: Node.js Express server implementing the exact mathematical TF-IDF, Logistic Regression (L2-regularized gradient optimization), and Multinomial Naive Bayes (Laplace-smoothed log-space) algorithms so the app executes real ML directly in browser-hosted containers without requiring pip.

## Dataset Requirements

Upload any CSV containing:
- A **review text** column (e.g., `reviewText`, `review`, `text`, `body`).
- Either a **sentiment label** column (`positive`/`negative` or `1`/`0`) or a **numeric rating** column (`1`–`5`).

Refer to `sample_reviews_format.csv` for a minimal schema example. No dataset is silently loaded or trained automatically.

## Machine Learning Methodology

1. **Train/Test Split Before Vectorization**: The dataset is split (default 80% training / 20% test, stratified when both classes have at least 2 samples) with a fixed `random_state` **before** fitting the TF-IDF vectorizer.
2. **TF-IDF Vectorization**: Fitted strictly on training text (`fit_transform`), then applied to test and prediction text (`transform`) to prevent data leakage.
3. **Logistic Regression**: L2-regularized binary classifier outputting calibrated class probabilities.
4. **Multinomial Naive Bayes**: Generative probabilistic text classifier with Laplace smoothing (`alpha`).
5. **Evaluation**: All metrics (Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report) are computed exclusively on the held-out test set.

## System Architecture

```text
backend/
  app.py              # FastAPI REST endpoints
  dataset_handler.py  # CSV validation, column mapping, stats
  preprocessing.py    # NLTK + regex NLP pipeline
  model_training.py   # Leakage-free TF-IDF + LR & MNB training
  prediction.py       # Single & batch inference with term explanations
  evaluation.py       # Test-set metrics & confusion matrix
  requirements.txt    # Python dependencies

server/
  mlEngine.ts         # Exact mathematical ML engine for Node.js runtime
server.ts             # Express API + Vite dev/production server

src/
  components/         # Sidebar, layout shell, reusable UI primitives
  pages/              # 7 modular workflow pages
  services/           # REST API client
  types/              # Shared TypeScript interfaces
  App.tsx             # Navigation shell and state hydration
```

## Local Setup Instructions (Windows & VS Code)

### Prerequisites
- Python 3.10+ installed and added to `PATH`
- Node.js 18+ installed
- VS Code

### 1. Start the Python FastAPI Backend

Open a terminal in VS Code inside the project root:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

The FastAPI interactive API documentation will be available at `http://localhost:8000/docs`.

### 2. Start the Frontend (Connecting to FastAPI)

Open a second terminal in VS Code inside the project root:

```powershell
npm install
# Optionally point the Vite proxy/app to the FastAPI backend:
# set FASTAPI_URL=http://127.0.0.1:8000
npm run dev
```

Visit `http://localhost:3000` in your browser.

### Note on Google Colab
You can import `backend/preprocessing.py`, `backend/model_training.py`, `backend/prediction.py`, and `backend/evaluation.py` directly into a Colab notebook to run experiments on large Amazon review CSVs.

## Screenshots

- *Add Overview Dashboard screenshot here after running locally.*
- *Add Dataset Explorer & Preprocessing comparison screenshots here.*
- *Add Model Evaluation & Prediction screenshots here.*

## License

MIT License
