import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import Papa from 'papaparse';
import { createServer as createViteServer } from 'vite';
import {
  computeDatasetSummary,
  evaluateModel,
  extractTfidfAndSplit,
  predictBatchTexts,
  predictSingleText,
  preprocessCorpus,
  trainLogisticRegression,
  trainMultinomialNB,
  type DatasetSummary,
  type FittedVectorizer,
  type LabeledRow,
  type LogisticRegressionModel,
  type ModelEvaluationResult,
  type MultinomialNBModel,
  type PreprocessingComparison,
  type PreprocessingStats,
  type SparseRow,
  type TfidfMetadata,
} from './server/mlEngine.ts';

interface ActivityEntry {
  id: string;
  action: string;
  detail: string;
  timestamp: string;
}

interface WorkspaceState {
  rawRecords: Record<string, unknown>[] | null;
  columns: string[];
  labeledRows: LabeledRow[];
  datasetSummary: DatasetSummary | null;
  cleanedTexts: string[] | null;
  preprocessStats: PreprocessingStats | null;
  preprocessComparisons: PreprocessingComparison[];
  removeStopwords: boolean;
  preserveNegations: boolean;
  tfidf: {
    vectorizer: FittedVectorizer;
    XTrain: SparseRow[];
    XTest: SparseRow[];
    yTrain: number[];
    yTest: number[];
    metadata: TfidfMetadata;
  } | null;
  trained: {
    logistic_regression: LogisticRegressionModel;
    multinomial_nb: MultinomialNBModel;
    trainedAt: string;
    configs: {
      logistic_regression: { name: string; C: number; maxIter: number; randomState: number; solver: string };
      multinomial_nb: { name: string; alpha: number; fitPrior: boolean };
    };
  } | null;
  evaluations: {
    logistic_regression: ModelEvaluationResult;
    multinomial_nb: ModelEvaluationResult;
  } | null;
  selectedModel: 'logistic_regression' | 'multinomial_nb';
  activity: ActivityEntry[];
}

const state: WorkspaceState = {
  rawRecords: null,
  columns: [],
  labeledRows: [],
  datasetSummary: null,
  cleanedTexts: null,
  preprocessStats: null,
  preprocessComparisons: [],
  removeStopwords: true,
  preserveNegations: true,
  tfidf: null,
  trained: null,
  evaluations: null,
  selectedModel: 'logistic_regression',
  activity: [],
};

function logActivity(action: string, detail: string) {
  state.activity.unshift({
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    action,
    detail,
    timestamp: new Date().toISOString(),
  });
  if (state.activity.length > 15) state.activity.length = 15;
}

function resetDownstream(level: 'preprocess' | 'tfidf' | 'train') {
  if (level === 'preprocess') {
    state.cleanedTexts = null;
    state.preprocessStats = null;
    state.preprocessComparisons = [];
    state.tfidf = null;
    state.trained = null;
    state.evaluations = null;
  } else if (level === 'tfidf') {
    state.tfidf = null;
    state.trained = null;
    state.evaluations = null;
  } else {
    state.trained = null;
    state.evaluations = null;
  }
}

function parseCsvText(csvContent: string): { records: Record<string, unknown>[]; columns: string[] } {
  const cleaned = csvContent.replace(/^\uFEFF/, '');
  if (!cleaned.trim()) {
    throw new Error('The uploaded CSV file is empty. Please choose a valid dataset.');
  }

  const parsed = Papa.parse<Record<string, unknown>>(cleaned, {
    header: true,
    skipEmptyLines: 'greedy',
    transformHeader: (header) => header.trim(),
  });

  const fatalError = parsed.errors.find((e) => e.type === 'Delimiter' || e.type === 'FieldMismatch');
  if (parsed.data.length === 0) {
    throw new Error(
      fatalError
        ? `Could not parse the CSV file: ${fatalError.message}`
        : 'The CSV file contains headers but no data rows.'
    );
  }

  const columns = (parsed.meta.fields ?? []).map((f) => f.trim()).filter(Boolean);
  if (columns.length === 0) {
    throw new Error('No column headers were found in the uploaded CSV file.');
  }

  return { records: parsed.data, columns };
}

function autoDetectColumns(columns: string[]): {
  textColumn: string;
  labelColumn: string;
  labelMode: 'sentiment' | 'rating';
} {
  const lowerMap = new Map<string, string>();
  for (const col of columns) lowerMap.set(col.toLowerCase(), col);

  const textCandidates = ['reviewtext', 'review_text', 'review', 'text', 'body', 'comment', 'summary'];
  const sentimentCandidates = ['sentiment', 'label', 'polarity', 'target'];
  const ratingCandidates = ['rating', 'score', 'stars', 'overall', 'star_rating'];

  const textColumn = textCandidates.map((k) => lowerMap.get(k)).find(Boolean) ?? columns[0];
  const sentimentMatch = sentimentCandidates.map((k) => lowerMap.get(k)).find(Boolean);
  if (sentimentMatch) {
    return { textColumn, labelColumn: sentimentMatch, labelMode: 'sentiment' };
  }
  const ratingMatch = ratingCandidates.map((k) => lowerMap.get(k)).find(Boolean);
  if (ratingMatch) {
    return { textColumn, labelColumn: ratingMatch, labelMode: 'rating' };
  }
  return { textColumn, labelColumn: columns[Math.min(1, columns.length - 1)], labelMode: 'sentiment' };
}

function escapeCsvCell(val: unknown): string {
  let str = val === null || val === undefined ? '' : String(val);
  // Protect against spreadsheet formula injection
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '30mb' }));

app.get('/api/health', (_req: Request, res: Response) => {
  res.json({ status: 'ok', engine: 'tfidf-lr-mnb-server' });
});

app.get('/api/state', (_req: Request, res: Response) => {
  res.json({
    dataset: state.datasetSummary,
    preprocessing: state.preprocessStats,
    preprocessingComparisons: state.preprocessComparisons,
    tfidf: state.tfidf ? state.tfidf.metadata : null,
    training: {
      trained: state.trained !== null,
      trainedAt: state.trained?.trainedAt ?? null,
      configs: state.trained?.configs ?? null,
      selectedModel: state.selectedModel,
      trainSamples: state.tfidf?.metadata.trainSamples ?? 0,
      testSamples: state.tfidf?.metadata.testSamples ?? 0,
    },
    evaluations: state.evaluations,
    activity: state.activity,
  });
});

app.post('/api/dataset/upload', (req: Request, res: Response) => {
  try {
    const { filename, csvContent } = req.body as { filename?: unknown; csvContent?: unknown };
    if (typeof filename !== 'string' || !filename.trim()) {
      res.status(400).json({ error: 'A valid filename is required.' });
      return;
    }
    if (!filename.trim().toLowerCase().endsWith('.csv')) {
      res.status(400).json({ error: 'Please upload a valid .csv file.' });
      return;
    }
    if (typeof csvContent !== 'string' || !csvContent.trim()) {
      res.status(400).json({ error: 'CSV content is empty. Please choose a valid dataset file.' });
      return;
    }

    const safeName = path.basename(filename.trim()).slice(0, 120);
    const { records, columns } = parseCsvText(csvContent);
    const detected = autoDetectColumns(columns);

    const { summary, labeledRows } = computeDatasetSummary(
      records,
      columns,
      safeName,
      detected.textColumn,
      detected.labelColumn,
      detected.labelMode
    );

    state.rawRecords = records;
    state.columns = columns;
    state.datasetSummary = summary;
    state.labeledRows = labeledRows;
    resetDownstream('preprocess');
    logActivity('Dataset uploaded', `${safeName} (${summary.totalRows.toLocaleString()} rows, ${summary.totalColumns} columns)`);

    res.json({ dataset: summary, rows: labeledRows.slice(0, 20) });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to process the CSV dataset.' });
  }
});

app.post('/api/dataset/configure', (req: Request, res: Response) => {
  try {
    if (!state.rawRecords || !state.datasetSummary) {
      res.status(400).json({ error: 'No dataset has been uploaded yet.' });
      return;
    }
    const {
      textColumn,
      labelColumn,
      labelMode,
      ratingPositiveMin = 4,
      ratingNegativeMax = 2,
      neutralPolicy = 'exclude',
    } = req.body as {
      textColumn?: unknown;
      labelColumn?: unknown;
      labelMode?: unknown;
      ratingPositiveMin?: unknown;
      ratingNegativeMax?: unknown;
      neutralPolicy?: unknown;
    };

    if (typeof textColumn !== 'string' || typeof labelColumn !== 'string') {
      res.status(400).json({ error: 'Please select both a review text column and a target column.' });
      return;
    }
    if (labelMode !== 'sentiment' && labelMode !== 'rating') {
      res.status(400).json({ error: 'Label mode must be either "sentiment" or "rating".' });
      return;
    }
    if (neutralPolicy !== 'exclude' && neutralPolicy !== 'positive' && neutralPolicy !== 'negative') {
      res.status(400).json({ error: 'Invalid neutral rating policy.' });
      return;
    }

    const posMin = Number(ratingPositiveMin);
    const negMax = Number(ratingNegativeMax);
    if (!Number.isFinite(posMin) || !Number.isFinite(negMax)) {
      res.status(400).json({ error: 'Rating thresholds must be valid numbers.' });
      return;
    }

    const { summary, labeledRows } = computeDatasetSummary(
      state.rawRecords,
      state.columns,
      state.datasetSummary.filename,
      textColumn,
      labelColumn,
      labelMode,
      posMin,
      negMax,
      neutralPolicy
    );

    state.datasetSummary = summary;
    state.labeledRows = labeledRows;
    resetDownstream('preprocess');
    logActivity('Columns configured', `Text: ${textColumn} · Target: ${labelColumn} (${labelMode})`);

    res.json({ dataset: summary });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to update dataset configuration.' });
  }
});

app.get('/api/dataset/rows', (req: Request, res: Response) => {
  const search = typeof req.query.search === 'string' ? req.query.search.trim().toLowerCase() : '';
  const sentiment = typeof req.query.sentiment === 'string' ? req.query.sentiment : 'all';
  const page = Math.max(1, Number(req.query.page) || 1);
  const pageSize = Math.min(100, Math.max(5, Number(req.query.pageSize) || 20));

  let rows = state.labeledRows;
  if (sentiment === 'positive' || sentiment === 'negative') {
    rows = rows.filter((r) => r.sentiment === sentiment);
  }
  if (search) {
    rows = rows.filter((r) => r.reviewText.toLowerCase().includes(search));
  }

  const total = rows.length;
  const start = (page - 1) * pageSize;
  res.json({
    rows: rows.slice(start, start + pageSize),
    total,
    page,
    pageSize,
  });
});

app.post('/api/dataset/clear', (_req: Request, res: Response) => {
  state.rawRecords = null;
  state.columns = [];
  state.labeledRows = [];
  state.datasetSummary = null;
  resetDownstream('preprocess');
  logActivity('Workspace cleared', 'Uploaded dataset and trained models removed');
  res.json({ ok: true });
});

app.post('/api/preprocess', (req: Request, res: Response) => {
  if (state.labeledRows.length === 0) {
    res.status(400).json({ error: 'Upload and configure a valid dataset first.' });
    return;
  }

  const removeStopwords = req.body?.removeStopwords !== false;
  const preserveNegations = req.body?.preserveNegations !== false;

  const result = preprocessCorpus(
    state.labeledRows.map((r) => r.reviewText),
    removeStopwords,
    preserveNegations
  );

  state.removeStopwords = removeStopwords;
  state.preserveNegations = preserveNegations;
  state.cleanedTexts = result.cleanedTexts;
  state.preprocessStats = result.stats;
  state.preprocessComparisons = result.comparisons;
  resetDownstream('tfidf');

  logActivity(
    'Text preprocessing complete',
    `Cleaned ${result.stats.totalProcessed.toLocaleString()} reviews (${result.stats.reductionPct}% token reduction)`
  );

  res.json({ stats: result.stats, comparisons: result.comparisons });
});

app.post('/api/tfidf', (req: Request, res: Response) => {
  try {
    if (!state.cleanedTexts || state.labeledRows.length === 0) {
      res.status(400).json({ error: 'Run text preprocessing before extracting TF-IDF features.' });
      return;
    }

    const maxFeatures = Math.min(20000, Math.max(100, Math.round(Number(req.body?.maxFeatures) || 2500)));
    const ngramMax = Number(req.body?.ngramMax) === 1 ? 1 : 2;
    const rawTestSize = Number(req.body?.testSize);
    const testSize = Number.isFinite(rawTestSize) ? Math.min(0.4, Math.max(0.1, rawTestSize)) : 0.2;
    const randomState = Math.round(Number(req.body?.randomState) || 42);

    const bundle = extractTfidfAndSplit(
      state.cleanedTexts,
      state.labeledRows.map((r) => r.sentiment),
      maxFeatures,
      ngramMax,
      testSize,
      randomState
    );

    state.tfidf = bundle;
    resetDownstream('train');

    logActivity(
      'TF-IDF extracted',
      `${bundle.metadata.vocabularySize.toLocaleString()} features (${bundle.metadata.trainSamples} train / ${bundle.metadata.testSamples} test)`
    );

    res.json(bundle.metadata);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to extract TF-IDF features.' });
  }
});

app.post('/api/train', (req: Request, res: Response) => {
  try {
    if (!state.tfidf) {
      res.status(400).json({ error: 'Extract TF-IDF features before training models.' });
      return;
    }

    const rawC = Number(req.body?.cValue);
    const rawAlpha = Number(req.body?.alphaValue);
    const cValue = Number.isFinite(rawC) ? Math.min(100, Math.max(0.01, rawC)) : 1.0;
    const alphaValue = Number.isFinite(rawAlpha) ? Math.min(100, Math.max(0.01, rawAlpha)) : 1.0;
    const maxIter = Math.min(5000, Math.max(100, Math.round(Number(req.body?.maxIter) || 1000)));
    const randomState = Math.round(Number(req.body?.randomState) || 42);

    const vocabSize = state.tfidf.vectorizer.terms.length;
    const lrModel = trainLogisticRegression(
      state.tfidf.XTrain,
      state.tfidf.yTrain,
      vocabSize,
      cValue,
      maxIter,
      randomState
    );
    const nbModel = trainMultinomialNB(state.tfidf.XTrain, state.tfidf.yTrain, vocabSize, alphaValue);

    const trainedAt = new Date().toISOString();
    const configs = {
      logistic_regression: {
        name: 'Logistic Regression',
        C: cValue,
        maxIter,
        randomState,
        solver: 'L2 Cross-Entropy (Adam)',
      },
      multinomial_nb: {
        name: 'Multinomial Naive Bayes',
        alpha: alphaValue,
        fitPrior: true,
      },
    };

    state.trained = {
      logistic_regression: lrModel,
      multinomial_nb: nbModel,
      trainedAt,
      configs,
    };

    const lrEval = evaluateModel(
      'Logistic Regression',
      'logistic_regression',
      lrModel,
      state.tfidf.XTest,
      state.tfidf.yTest
    );
    const nbEval = evaluateModel(
      'Multinomial Naive Bayes',
      'multinomial_nb',
      nbModel,
      state.tfidf.XTest,
      state.tfidf.yTest
    );

    state.evaluations = {
      logistic_regression: lrEval,
      multinomial_nb: nbEval,
    };

    logActivity(
      'Models trained',
      `LR ${(lrEval.accuracy * 100).toFixed(1)}% · NB ${(nbEval.accuracy * 100).toFixed(1)}% test accuracy`
    );

    res.json({
      trained: true,
      trainedAt,
      configs,
      selectedModel: state.selectedModel,
      evaluations: state.evaluations,
    });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Model training failed.' });
  }
});

app.post('/api/model/select', (req: Request, res: Response) => {
  const modelKey = req.body?.modelKey;
  if (modelKey !== 'logistic_regression' && modelKey !== 'multinomial_nb') {
    res.status(400).json({ error: 'Invalid model key.' });
    return;
  }
  state.selectedModel = modelKey;
  res.json({ selectedModel: modelKey });
});

app.post('/api/predict', (req: Request, res: Response) => {
  try {
    if (!state.trained || !state.tfidf) {
      res.status(400).json({ error: 'Train the sentiment models before making predictions.' });
      return;
    }

    const text = req.body?.text;
    if (typeof text !== 'string' || !text.trim()) {
      res.status(400).json({ error: 'Please enter a product review before predicting sentiment.' });
      return;
    }

    const requestedKey = req.body?.modelKey ?? state.selectedModel;
    if (requestedKey !== 'logistic_regression' && requestedKey !== 'multinomial_nb') {
      res.status(400).json({ error: 'Invalid model selection.' });
      return;
    }
    const activeKey: 'logistic_regression' | 'multinomial_nb' = requestedKey;

    const result = predictSingleText(
      text,
      activeKey,
      state.trained[activeKey],
      state.tfidf.vectorizer,
      state.removeStopwords,
      state.preserveNegations
    );
    res.json(result);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Prediction failed.' });
  }
});

app.post('/api/predict/batch', (req: Request, res: Response) => {
  try {
    if (!state.trained || !state.tfidf) {
      res.status(400).json({ error: 'Train the sentiment models before running batch predictions.' });
      return;
    }

    const { filename, csvContent, textColumn, modelKey } = req.body as {
      filename?: unknown;
      csvContent?: unknown;
      textColumn?: unknown;
      modelKey?: unknown;
    };

    if (typeof csvContent !== 'string' || !csvContent.trim()) {
      res.status(400).json({ error: 'Please upload a valid CSV file for batch prediction.' });
      return;
    }

    const { records, columns } = parseCsvText(csvContent);
    const chosenCol =
      typeof textColumn === 'string' && columns.includes(textColumn.trim())
        ? textColumn.trim()
        : autoDetectColumns(columns).textColumn;

    const activeKey: 'logistic_regression' | 'multinomial_nb' =
      modelKey === 'logistic_regression' || modelKey === 'multinomial_nb'
        ? modelKey
        : state.selectedModel;

    const texts = records.map((r) => (r[chosenCol] !== null && r[chosenCol] !== undefined ? String(r[chosenCol]) : ''));
    const results = predictBatchTexts(
      texts,
      activeKey,
      state.trained[activeKey],
      state.tfidf.vectorizer,
      state.removeStopwords,
      state.preserveNegations
    );

    const safeName = typeof filename === 'string' ? path.basename(filename).slice(0, 120) : 'batch.csv';
    logActivity('Batch prediction complete', `Scored ${results.length.toLocaleString()} rows from ${safeName}`);

    const csvHeader = 'rowIndex,reviewText,cleanedText,sentiment,confidence,positiveProbability,negativeProbability';
    const csvLines = results.map((r) =>
      [
        r.rowIndex,
        escapeCsvCell(r.reviewText),
        escapeCsvCell(r.cleanedText),
        r.sentiment,
        r.confidence,
        r.positiveProbability,
        r.negativeProbability,
      ].join(',')
    );

    res.json({
      textColumn: chosenCol,
      modelKey: activeKey,
      modelUsed: activeKey === 'logistic_regression' ? 'Logistic Regression' : 'Multinomial Naive Bayes',
      total: results.length,
      positiveCount: results.filter((r) => r.sentiment === 'positive').length,
      negativeCount: results.filter((r) => r.sentiment === 'negative').length,
      skippedCount: results.filter((r) => r.sentiment === 'skipped').length,
      results: results.slice(0, 200),
      csvDownload: [csvHeader, ...csvLines].join('\n'),
    });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Batch prediction failed.' });
  }
});

app.get('/api/evaluation', (_req: Request, res: Response) => {
  if (!state.evaluations) {
    res.status(400).json({ error: 'Train the models first to compute evaluation metrics.' });
    return;
  }
  res.json(state.evaluations);
});

app.get('/api/sample-csv', (_req: Request, res: Response) => {
  const samplePath = path.resolve(process.cwd(), 'sample_reviews_format.csv');
  if (fs.existsSync(samplePath)) {
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="sample_reviews_format.csv"');
    res.sendFile(samplePath);
    return;
  }
  const fallback =
    'reviewText,rating,sentiment\n' +
    '"The build quality is solid and battery lasts all week.",5,positive\n' +
    '"Stopped working after three days and support never replied.",1,negative\n';
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="sample_reviews_format.csv"');
  res.send(fallback);
});

async function startServer() {
  const port = Number(process.env.PORT) || 3000;
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (req: Request, res: Response) => {
      if (req.path.startsWith('/api/')) {
        res.status(404).json({ error: 'API route not found.' });
        return;
      }
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`ReviewSense AI server running on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
