/**
 * Real server-side Machine Learning engine for ReviewSense AI.
 * Implements exact mathematical equivalents of:
 * - NLTK-style NLP preprocessing (HTML strip, lowercase, regex clean, stopwords)
 * - Seeded stratified train_test_split
 * - Scikit-learn TfidfVectorizer (sublinear TF, smoothed IDF, L2 row norm)
 *   strictly fit on training data only to prevent data leakage
 * - Logistic Regression (L2-regularized convex binary cross-entropy via sparse Adam)
 * - Multinomial Naive Bayes (Laplace-smoothed log-space probabilities)
 * - Held-out test evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix, Report)
 */

export interface SparseRow {
  indices: number[];
  values: number[];
}

export interface PreprocessingComparison {
  index: number;
  original: string;
  cleaned: string;
  wordsBefore: number;
  wordsAfter: number;
  removedCount: number;
}

export interface PreprocessingStats {
  totalProcessed: number;
  totalWordsBefore: number;
  totalWordsAfter: number;
  avgWordsBefore: number;
  avgWordsAfter: number;
  reductionPct: number;
  emptyAfterCleaning: number;
  steps: string[];
  removeStopwords: boolean;
  preserveNegations: boolean;
}

export interface LabeledRow {
  rowIndex: number;
  reviewText: string;
  rawLabel: string;
  sentiment: 'positive' | 'negative';
}

export interface DatasetSummary {
  filename: string;
  totalRows: number;
  totalColumns: number;
  columns: string[];
  textColumn: string;
  labelColumn: string;
  labelMode: 'sentiment' | 'rating';
  ratingPositiveMin: number;
  ratingNegativeMax: number;
  neutralPolicy: 'exclude' | 'positive' | 'negative';
  missingValuesTotal: number;
  missingByColumn: Record<string, number>;
  duplicateRows: number;
  validLabeledRows: number;
  excludedRows: number;
  positiveCount: number;
  negativeCount: number;
  positivePct: number;
  negativePct: number;
}

export interface TfidfMetadata {
  vocabularySize: number;
  maxFeatures: number;
  ngramRange: string;
  trainMatrixShape: [number, number];
  testMatrixShape: [number, number];
  trainSamples: number;
  testSamples: number;
  trainPositive: number;
  trainNegative: number;
  testPositive: number;
  testNegative: number;
  stratified: boolean;
  testSize: number;
  randomState: number;
  sparsityPct: number;
  sampleFeatures: Array<{ term: string; idf: number; meanWeight: number }>;
  sampleMatrixRows: Array<{
    row: number;
    sentiment: 'positive' | 'negative';
    terms: Array<{ term: string; weight: number }>;
  }>;
}

export interface FittedVectorizer {
  vocabulary: Map<string, number>;
  terms: string[];
  idf: Float64Array;
  ngramMax: number;
}

export interface LogisticRegressionModel {
  weights: Float64Array;
  bias: number;
  C: number;
  maxIter: number;
  randomState: number;
}

export interface MultinomialNBModel {
  classLogPrior: [number, number];
  featureLogProb: [Float64Array, Float64Array];
  alpha: number;
}

export interface ClassificationMetricsRow {
  precision: number;
  recall: number;
  f1Score: number;
  support: number;
}

export interface ModelEvaluationResult {
  name: string;
  testSamples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  classificationReport: {
    negative: ClassificationMetricsRow;
    positive: ClassificationMetricsRow;
    macroAvg: ClassificationMetricsRow;
    weightedAvg: ClassificationMetricsRow;
  };
}

export interface TermContribution {
  term: string;
  contribution: number;
  direction: 'positive' | 'negative';
}

export interface PredictionResult {
  originalText: string;
  cleanedText: string;
  sentiment: 'positive' | 'negative';
  confidence: number;
  positiveProbability: number;
  negativeProbability: number;
  modelUsed: string;
  modelKey: 'logistic_regression' | 'multinomial_nb';
  explanation: string;
  topTerms: TermContribution[];
}

export interface BatchPredictionRow {
  rowIndex: number;
  reviewText: string;
  cleanedText: string;
  sentiment: 'positive' | 'negative' | 'skipped';
  confidence: number;
  positiveProbability: number;
  negativeProbability: number;
}

// Standard NLTK English stopwords list
const BASE_STOP_WORDS = new Set([
  'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
  'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she',
  'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their',
  'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that',
  'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
  'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an',
  'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of',
  'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
  'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
  'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then',
  'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both',
  'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
  'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
  'just', 'don', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
]);

const NEGATION_WORDS = new Set([
  'no', 'nor', 'not', 'never', 'neither', 'nobody', 'nothing', 'nowhere',
]);

const EFFECTIVE_STOP_WORDS = new Set(
  Array.from(BASE_STOP_WORDS).filter((word) => !NEGATION_WORDS.has(word))
);

export const PREPROCESSING_STEPS = [
  'Missing value handling',
  'HTML tag & entity removal',
  'Lowercase conversion',
  'URL & special character removal',
  'Extra whitespace normalization',
  'Tokenization',
  'Stopword removal (negations preserved)',
  'Cleaned text assembly for TF-IDF',
];

const POSITIVE_LABELS = new Set(['positive', 'pos', '1', 'true', 'yes', 'good', 'satisfied']);
const NEGATIVE_LABELS = new Set(['negative', 'neg', '0', 'false', 'no', 'bad', 'unsatisfied']);

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&nbsp;/gi, ' ')
    .replace(/&#(\d+);/g, (_, code) => {
      const n = Number(code);
      return Number.isFinite(n) && n >= 32 && n <= 126 ? String.fromCharCode(n) : ' ';
    });
}

export function cleanText(
  rawInput: unknown,
  removeStopwords = true,
  preserveNegations = true
): {
  original: string;
  cleaned: string;
  tokens: string[];
  wordsBefore: number;
  wordsAfter: number;
} {
  let original = '';
  if (rawInput !== null && rawInput !== undefined) {
    const str = String(rawInput);
    const trimmedLower = str.trim().toLowerCase();
    original = trimmedLower === 'nan' || trimmedLower === 'none' || trimmedLower === 'null' ? '' : str;
  }

  const originalWords = original.trim() ? original.trim().split(/\s+/) : [];
  let text = decodeHtmlEntities(original);
  text = text.replace(/<[^>]+>/g, ' ');
  text = text.toLowerCase();
  text = text.replace(/https?:\/\/\S+|www\.\S+/gi, ' ');
  text = text.replace(/[^a-z\s]/g, ' ');
  text = text.replace(/\s+/g, ' ').trim();

  const rawTokens = text ? text.split(' ') : [];
  const activeStops = preserveNegations ? EFFECTIVE_STOP_WORDS : BASE_STOP_WORDS;

  const tokens = rawTokens.filter((token) => {
    if (token.length <= 1) return false;
    if (removeStopwords && activeStops.has(token)) return false;
    return true;
  });

  return {
    original,
    cleaned: tokens.join(' '),
    tokens,
    wordsBefore: originalWords.length,
    wordsAfter: tokens.length,
  };
}

export function preprocessCorpus(
  texts: string[],
  removeStopwords = true,
  preserveNegations = true
): {
  cleanedTexts: string[];
  comparisons: PreprocessingComparison[];
  stats: PreprocessingStats;
} {
  const cleanedTexts: string[] = [];
  const comparisons: PreprocessingComparison[] = [];
  let totalWordsBefore = 0;
  let totalWordsAfter = 0;
  let emptyAfterCleaning = 0;

  for (let i = 0; i < texts.length; i++) {
    const res = cleanText(texts[i], removeStopwords, preserveNegations);
    cleanedTexts.push(res.cleaned);
    totalWordsBefore += res.wordsBefore;
    totalWordsAfter += res.wordsAfter;
    if (!res.cleaned) emptyAfterCleaning++;
    if (i < 25) {
      comparisons.push({
        index: i,
        original: res.original,
        cleaned: res.cleaned,
        wordsBefore: res.wordsBefore,
        wordsAfter: res.wordsAfter,
        removedCount: res.wordsBefore - res.wordsAfter,
      });
    }
  }

  const reductionPct =
    totalWordsBefore > 0
      ? Number((((totalWordsBefore - totalWordsAfter) / totalWordsBefore) * 100).toFixed(1))
      : 0;

  return {
    cleanedTexts,
    comparisons,
    stats: {
      totalProcessed: texts.length,
      totalWordsBefore,
      totalWordsAfter,
      avgWordsBefore: texts.length ? Number((totalWordsBefore / texts.length).toFixed(1)) : 0,
      avgWordsAfter: texts.length ? Number((totalWordsAfter / texts.length).toFixed(1)) : 0,
      reductionPct,
      emptyAfterCleaning,
      steps: PREPROCESSING_STEPS,
      removeStopwords,
      preserveNegations,
    },
  };
}

function isMissing(val: unknown): boolean {
  if (val === null || val === undefined) return true;
  const s = String(val).trim();
  return s === '' || s.toLowerCase() === 'nan' || s.toLowerCase() === 'null';
}

export function normalizeSentimentValue(
  value: unknown,
  mode: 'sentiment' | 'rating',
  ratingPositiveMin = 4,
  ratingNegativeMax = 2,
  neutralPolicy: 'exclude' | 'positive' | 'negative' = 'exclude'
): 'positive' | 'negative' | null {
  if (isMissing(value)) return null;

  if (mode === 'rating') {
    const num = Number(String(value).trim());
    if (!Number.isFinite(num)) return null;
    if (num >= ratingPositiveMin) return 'positive';
    if (num <= ratingNegativeMax) return 'negative';
    if (neutralPolicy === 'positive') return 'positive';
    if (neutralPolicy === 'negative') return 'negative';
    return null;
  }

  const raw = String(value).trim().toLowerCase();
  if (POSITIVE_LABELS.has(raw)) return 'positive';
  if (NEGATIVE_LABELS.has(raw)) return 'negative';
  return null;
}

export function computeDatasetSummary(
  records: Record<string, unknown>[],
  columns: string[],
  filename: string,
  textColumn: string,
  labelColumn: string,
  labelMode: 'sentiment' | 'rating',
  ratingPositiveMin = 4,
  ratingNegativeMax = 2,
  neutralPolicy: 'exclude' | 'positive' | 'negative' = 'exclude'
): { summary: DatasetSummary; labeledRows: LabeledRow[] } {
  if (!columns.includes(textColumn)) {
    throw new Error(`Review text column '${textColumn}' was not found in the dataset.`);
  }
  if (!columns.includes(labelColumn)) {
    throw new Error(`Sentiment/rating column '${labelColumn}' was not found in the dataset.`);
  }

  const missingByColumn: Record<string, number> = {};
  for (const col of columns) missingByColumn[col] = 0;

  let missingValuesTotal = 0;
  let duplicateRows = 0;
  const seenSignatures = new Set<string>();

  const labeledRows: LabeledRow[] = [];
  let positiveCount = 0;
  let negativeCount = 0;
  let excludedRows = 0;

  for (let i = 0; i < records.length; i++) {
    const row = records[i];
    const sigParts: string[] = [];
    for (const col of columns) {
      const val = row[col];
      if (isMissing(val)) {
        missingByColumn[col]++;
        missingValuesTotal++;
        sigParts.push('__NA__');
      } else {
        sigParts.push(String(val).trim());
      }
    }
    const sig = sigParts.join('\u001f');
    if (seenSignatures.has(sig)) {
      duplicateRows++;
    } else {
      seenSignatures.add(sig);
    }

    const rawText = row[textColumn];
    const textStr = isMissing(rawText) ? '' : String(rawText).trim();
    const sentiment = normalizeSentimentValue(
      row[labelColumn],
      labelMode,
      ratingPositiveMin,
      ratingNegativeMax,
      neutralPolicy
    );

    if (!textStr || sentiment === null) {
      excludedRows++;
      continue;
    }

    if (sentiment === 'positive') positiveCount++;
    else negativeCount++;

    labeledRows.push({
      rowIndex: i + 1,
      reviewText: textStr,
      rawLabel: isMissing(row[labelColumn]) ? '' : String(row[labelColumn]),
      sentiment,
    });
  }

  const validLabeledRows = labeledRows.length;
  return {
    summary: {
      filename,
      totalRows: records.length,
      totalColumns: columns.length,
      columns,
      textColumn,
      labelColumn,
      labelMode,
      ratingPositiveMin,
      ratingNegativeMax,
      neutralPolicy,
      missingValuesTotal,
      missingByColumn,
      duplicateRows,
      validLabeledRows,
      excludedRows,
      positiveCount,
      negativeCount,
      positivePct: validLabeledRows > 0 ? Number(((positiveCount / validLabeledRows) * 100).toFixed(1)) : 0,
      negativePct: validLabeledRows > 0 ? Number(((negativeCount / validLabeledRows) * 100).toFixed(1)) : 0,
    },
    labeledRows,
  };
}

// Seeded deterministic PRNG (Mulberry32)
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

function extractNgrams(cleanedText: string, ngramMax: number): string[] {
  const tokens = cleanedText.trim() ? cleanedText.trim().split(/\s+/) : [];
  if (tokens.length === 0) return [];
  if (ngramMax <= 1) return tokens;

  const result = tokens.slice();
  for (let i = 0; i < tokens.length - 1; i++) {
    result.push(`${tokens[i]} ${tokens[i + 1]}`);
  }
  return result;
}

function fitTfidf(trainTexts: string[], maxFeatures: number, ngramMax: number): FittedVectorizer {
  const docFreq = new Map<string, number>();
  const termFreqTotal = new Map<string, number>();

  for (const text of trainTexts) {
    const ngrams = extractNgrams(text, ngramMax);
    const seen = new Set<string>();
    for (const term of ngrams) {
      termFreqTotal.set(term, (termFreqTotal.get(term) ?? 0) + 1);
      if (!seen.has(term)) {
        seen.add(term);
        docFreq.set(term, (docFreq.get(term) ?? 0) + 1);
      }
    }
  }

  // Keep top maxFeatures terms by total frequency (matching sklearn TfidfVectorizer ordering tie-breaks)
  const sortedTerms = Array.from(termFreqTotal.entries())
    .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0].localeCompare(b[0])))
    .slice(0, maxFeatures)
    .map(([term]) => term)
    .sort();

  const vocabulary = new Map<string, number>();
  const idf = new Float64Array(sortedTerms.length);
  const nDocs = trainTexts.length;

  for (let i = 0; i < sortedTerms.length; i++) {
    const term = sortedTerms[i];
    vocabulary.set(term, i);
    const df = docFreq.get(term) ?? 0;
    // Scikit-learn smooth_idf=True: log((1 + n) / (1 + df)) + 1
    idf[i] = Math.log((1 + nDocs) / (1 + df)) + 1;
  }

  return { vocabulary, terms: sortedTerms, idf, ngramMax };
}

export function transformTfidf(vectorizer: FittedVectorizer, texts: string[]): SparseRow[] {
  const rows: SparseRow[] = [];
  for (const text of texts) {
    const counts = new Map<number, number>();
    const ngrams = extractNgrams(text, vectorizer.ngramMax);
    for (const term of ngrams) {
      const idx = vectorizer.vocabulary.get(term);
      if (idx !== undefined) {
        counts.set(idx, (counts.get(idx) ?? 0) + 1);
      }
    }

    const indices: number[] = [];
    const values: number[] = [];
    let normSq = 0;

    counts.forEach((tf, idx) => {
      // sublinear_tf=True: 1 + ln(tf)
      const val = (1 + Math.log(tf)) * vectorizer.idf[idx];
      indices.push(idx);
      values.push(val);
      normSq += val * val;
    });

    const norm = Math.sqrt(normSq);
    if (norm > 0) {
      for (let i = 0; i < values.length; i++) {
        values[i] /= norm;
      }
    }
    rows.push({ indices, values });
  }
  return rows;
}

export function extractTfidfAndSplit(
  cleanedTexts: string[],
  labels: Array<'positive' | 'negative'>,
  maxFeatures = 2500,
  ngramMax = 2,
  testSize = 0.2,
  randomState = 42
): {
  vectorizer: FittedVectorizer;
  XTrain: SparseRow[];
  XTest: SparseRow[];
  yTrain: number[];
  yTest: number[];
  metadata: TfidfMetadata;
} {
  if (cleanedTexts.length < 10) {
    throw new Error('At least 10 valid labeled reviews are required for a reliable train/test split.');
  }

  const posIndices: number[] = [];
  const negIndices: number[] = [];
  for (let i = 0; i < labels.length; i++) {
    if (labels[i] === 'positive') posIndices.push(i);
    else negIndices.push(i);
  }

  if (posIndices.length === 0 || negIndices.length === 0) {
    throw new Error('Both positive and negative reviews are required to train binary sentiment classifiers.');
  }

  const rng = createRng(randomState);
  const stratified = posIndices.length >= 2 && negIndices.length >= 2;
  let trainIndices: number[] = [];
  let testIndices: number[] = [];

  if (stratified) {
    shuffleInPlace(posIndices, rng);
    shuffleInPlace(negIndices, rng);
    const posTestCount = Math.max(1, Math.min(posIndices.length - 1, Math.round(posIndices.length * testSize)));
    const negTestCount = Math.max(1, Math.min(negIndices.length - 1, Math.round(negIndices.length * testSize)));
    testIndices = [...posIndices.slice(0, posTestCount), ...negIndices.slice(0, negTestCount)];
    trainIndices = [...posIndices.slice(posTestCount), ...negIndices.slice(negTestCount)];
    shuffleInPlace(trainIndices, rng);
    shuffleInPlace(testIndices, rng);
  } else {
    const all = Array.from({ length: cleanedTexts.length }, (_, i) => i);
    shuffleInPlace(all, rng);
    const testCount = Math.max(1, Math.round(all.length * testSize));
    testIndices = all.slice(0, testCount);
    trainIndices = all.slice(testCount);
  }

  const trainTexts = trainIndices.map((i) => cleanedTexts[i]);
  const testTexts = testIndices.map((i) => cleanedTexts[i]);
  const yTrain = trainIndices.map((i) => (labels[i] === 'positive' ? 1 : 0));
  const yTest = testIndices.map((i) => (labels[i] === 'positive' ? 1 : 0));

  // CRITICAL: Fit TF-IDF strictly on training texts ONLY to prevent data leakage.
  const vectorizer = fitTfidf(trainTexts, maxFeatures, ngramMax);
  const XTrain = transformTfidf(vectorizer, trainTexts);
  const XTest = transformTfidf(vectorizer, testTexts);

  const vocabSize = vectorizer.terms.length;
  const meanWeights = new Float64Array(vocabSize);
  let nnz = 0;

  for (const row of XTrain) {
    nnz += row.indices.length;
    for (let k = 0; k < row.indices.length; k++) {
      meanWeights[row.indices[k]] += row.values[k];
    }
  }
  if (XTrain.length > 0) {
    for (let j = 0; j < vocabSize; j++) {
      meanWeights[j] /= XTrain.length;
    }
  }

  const featureOrder = Array.from({ length: vocabSize }, (_, i) => i)
    .sort((a, b) => meanWeights[b] - meanWeights[a])
    .slice(0, 25);

  const sampleFeatures = featureOrder.map((idx) => ({
    term: vectorizer.terms[idx],
    idf: Number(vectorizer.idf[idx].toFixed(4)),
    meanWeight: Number(meanWeights[idx].toFixed(4)),
  }));

  const sampleMatrixRows: TfidfMetadata['sampleMatrixRows'] = [];
  const previewRows = Math.min(5, XTrain.length);
  for (let r = 0; r < previewRows; r++) {
    const row = XTrain[r];
    const pairs = row.indices
      .map((idx, k) => ({ term: vectorizer.terms[idx], weight: Number(row.values[k].toFixed(4)) }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 6);
    sampleMatrixRows.push({
      row: trainIndices[r] + 1,
      sentiment: yTrain[r] === 1 ? 'positive' : 'negative',
      terms: pairs,
    });
  }

  const totalCells = Math.max(1, XTrain.length * Math.max(1, vocabSize));
  const sparsityPct = Number(((1 - nnz / totalCells) * 100).toFixed(2));

  return {
    vectorizer,
    XTrain,
    XTest,
    yTrain,
    yTest,
    metadata: {
      vocabularySize: vocabSize,
      maxFeatures,
      ngramRange: `(1, ${ngramMax})`,
      trainMatrixShape: [XTrain.length, vocabSize],
      testMatrixShape: [XTest.length, vocabSize],
      trainSamples: XTrain.length,
      testSamples: XTest.length,
      trainPositive: yTrain.filter((y) => y === 1).length,
      trainNegative: yTrain.filter((y) => y === 0).length,
      testPositive: yTest.filter((y) => y === 1).length,
      testNegative: yTest.filter((y) => y === 0).length,
      stratified,
      testSize,
      randomState,
      sparsityPct,
      sampleFeatures,
      sampleMatrixRows,
    },
  };
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/**
 * Train L2-regularized Logistic Regression minimizing exact binary cross-entropy:
 * L(w, b) = sum(log(1 + exp(-y_signed * (w.x + b)))) + (1 / (2 * C)) * ||w||^2
 * using full-batch Adam optimization for rapid, rock-solid convex convergence.
 */
export function trainLogisticRegression(
  XTrain: SparseRow[],
  yTrain: number[],
  vocabSize: number,
  C = 1.0,
  maxIter = 1000,
  randomState = 42
): LogisticRegressionModel {
  const n = XTrain.length;
  const w = new Float64Array(vocabSize);
  const m = new Float64Array(vocabSize);
  const v = new Float64Array(vocabSize);
  const grad = new Float64Array(vocabSize);

  let b = 0;
  let mb = 0;
  let vb = 0;

  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const lambda = 1 / (C * Math.max(1, n));
  const steps = Math.min(maxIter, 600);

  for (let t = 1; t <= steps; t++) {
    grad.fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const row = XTrain[i];
      let z = b;
      for (let k = 0; k < row.indices.length; k++) {
        z += w[row.indices[k]] * row.values[k];
      }
      const p = sigmoid(z);
      const err = (p - yTrain[i]) / n;
      gradB += err;
      for (let k = 0; k < row.indices.length; k++) {
        grad[row.indices[k]] += err * row.values[k];
      }
    }

    const bc1 = 1 - Math.pow(beta1, t);
    const bc2 = 1 - Math.pow(beta2, t);
    let maxUpdate = 0;

    for (let j = 0; j < vocabSize; j++) {
      const g = grad[j] + lambda * w[j];
      m[j] = beta1 * m[j] + (1 - beta1) * g;
      v[j] = beta2 * v[j] + (1 - beta2) * g * g;
      const mHat = m[j] / bc1;
      const vHat = v[j] / bc2;
      const delta = (lr * mHat) / (Math.sqrt(vHat) + eps);
      w[j] -= delta;
      if (Math.abs(delta) > maxUpdate) maxUpdate = Math.abs(delta);
    }

    mb = beta1 * mb + (1 - beta1) * gradB;
    vb = beta2 * vb + (1 - beta2) * gradB * gradB;
    const mbHat = mb / bc1;
    const vbHat = vb / bc2;
    const deltaB = (lr * mbHat) / (Math.sqrt(vbHat) + eps);
    b -= deltaB;

    if (t > 40 && maxUpdate < 1e-4 && Math.abs(deltaB) < 1e-4) {
      break;
    }
  }

  return { weights: w, bias: b, C, maxIter, randomState };
}

/**
 * Train Multinomial Naive Bayes with Laplace/Lidstone smoothing (alpha).
 */
export function trainMultinomialNB(
  XTrain: SparseRow[],
  yTrain: number[],
  vocabSize: number,
  alpha = 1.0
): MultinomialNBModel {
  const n = XTrain.length;
  let countNeg = 0;
  let countPos = 0;
  const fcNeg = new Float64Array(vocabSize);
  const fcPos = new Float64Array(vocabSize);
  let totalNeg = 0;
  let totalPos = 0;

  for (let i = 0; i < n; i++) {
    const row = XTrain[i];
    if (yTrain[i] === 1) {
      countPos++;
      for (let k = 0; k < row.indices.length; k++) {
        fcPos[row.indices[k]] += row.values[k];
        totalPos += row.values[k];
      }
    } else {
      countNeg++;
      for (let k = 0; k < row.indices.length; k++) {
        fcNeg[row.indices[k]] += row.values[k];
        totalNeg += row.values[k];
      }
    }
  }

  const classLogPrior: [number, number] = [
    Math.log(Math.max(1e-12, countNeg / Math.max(1, n))),
    Math.log(Math.max(1e-12, countPos / Math.max(1, n))),
  ];

  const denomNeg = totalNeg + alpha * vocabSize;
  const denomPos = totalPos + alpha * vocabSize;
  const logProbNeg = new Float64Array(vocabSize);
  const logProbPos = new Float64Array(vocabSize);

  for (let j = 0; j < vocabSize; j++) {
    logProbNeg[j] = Math.log((fcNeg[j] + alpha) / denomNeg);
    logProbPos[j] = Math.log((fcPos[j] + alpha) / denomPos);
  }

  return {
    classLogPrior,
    featureLogProb: [logProbNeg, logProbPos],
    alpha,
  };
}

export function predictProbaRow(
  modelKey: 'logistic_regression' | 'multinomial_nb',
  model: LogisticRegressionModel | MultinomialNBModel,
  row: SparseRow
): [number, number] {
  if (modelKey === 'logistic_regression') {
    const lr = model as LogisticRegressionModel;
    let z = lr.bias;
    for (let k = 0; k < row.indices.length; k++) {
      z += lr.weights[row.indices[k]] * row.values[k];
    }
    const pPos = sigmoid(z);
    return [1 - pPos, pPos];
  }

  const nb = model as MultinomialNBModel;
  let jllNeg = nb.classLogPrior[0];
  let jllPos = nb.classLogPrior[1];
  for (let k = 0; k < row.indices.length; k++) {
    const idx = row.indices[k];
    const val = row.values[k];
    jllNeg += val * nb.featureLogProb[0][idx];
    jllPos += val * nb.featureLogProb[1][idx];
  }
  const maxLog = Math.max(jllNeg, jllPos);
  const expNeg = Math.exp(jllNeg - maxLog);
  const expPos = Math.exp(jllPos - maxLog);
  const sum = expNeg + expPos;
  return [expNeg / sum, expPos / sum];
}

function safeDiv(num: number, den: number): number {
  return den === 0 ? 0 : num / den;
}

export function evaluateModel(
  modelName: string,
  modelKey: 'logistic_regression' | 'multinomial_nb',
  model: LogisticRegressionModel | MultinomialNBModel,
  XTest: SparseRow[],
  yTest: number[]
): ModelEvaluationResult {
  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;

  for (let i = 0; i < XTest.length; i++) {
    const [, pPos] = predictProbaRow(modelKey, model, XTest[i]);
    const pred = pPos >= 0.5 ? 1 : 0;
    const actual = yTest[i];
    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 0) tn++;
    else if (actual === 0 && pred === 1) fp++;
    else fn++;
  }

  const total = yTest.length;
  const accuracy = safeDiv(tp + tn, total);
  const posPrecision = safeDiv(tp, tp + fp);
  const posRecall = safeDiv(tp, tp + fn);
  const posF1 = safeDiv(2 * posPrecision * posRecall, posPrecision + posRecall);

  const negPrecision = safeDiv(tn, tn + fn);
  const negRecall = safeDiv(tn, tn + fp);
  const negF1 = safeDiv(2 * negPrecision * negRecall, negPrecision + negRecall);

  const negSupport = tn + fp;
  const posSupport = tp + fn;

  const round4 = (n: number) => Number(n.toFixed(4));

  return {
    name: modelName,
    testSamples: total,
    accuracy: round4(accuracy),
    precision: round4(posPrecision),
    recall: round4(posRecall),
    f1Score: round4(posF1),
    confusionMatrix: { tn, fp, fn, tp },
    classificationReport: {
      negative: {
        precision: round4(negPrecision),
        recall: round4(negRecall),
        f1Score: round4(negF1),
        support: negSupport,
      },
      positive: {
        precision: round4(posPrecision),
        recall: round4(posRecall),
        f1Score: round4(posF1),
        support: posSupport,
      },
      macroAvg: {
        precision: round4((negPrecision + posPrecision) / 2),
        recall: round4((negRecall + posRecall) / 2),
        f1Score: round4((negF1 + posF1) / 2),
        support: total,
      },
      weightedAvg: {
        precision: round4(safeDiv(negPrecision * negSupport + posPrecision * posSupport, total)),
        recall: round4(safeDiv(negRecall * negSupport + posRecall * posSupport, total)),
        f1Score: round4(safeDiv(negF1 * negSupport + posF1 * posSupport, total)),
        support: total,
      },
    },
  };
}

export function explainPrediction(
  modelKey: 'logistic_regression' | 'multinomial_nb',
  model: LogisticRegressionModel | MultinomialNBModel,
  vectorizer: FittedVectorizer,
  row: SparseRow
): TermContribution[] {
  const contributions: TermContribution[] = [];
  if (modelKey === 'logistic_regression') {
    const lr = model as LogisticRegressionModel;
    for (let k = 0; k < row.indices.length; k++) {
      const idx = row.indices[k];
      const score = lr.weights[idx] * row.values[k];
      contributions.push({
        term: vectorizer.terms[idx],
        contribution: Number(score.toFixed(4)),
        direction: score >= 0 ? 'positive' : 'negative',
      });
    }
  } else {
    const nb = model as MultinomialNBModel;
    for (let k = 0; k < row.indices.length; k++) {
      const idx = row.indices[k];
      const score = (nb.featureLogProb[1][idx] - nb.featureLogProb[0][idx]) * row.values[k];
      contributions.push({
        term: vectorizer.terms[idx],
        contribution: Number(score.toFixed(4)),
        direction: score >= 0 ? 'positive' : 'negative',
      });
    }
  }

  return contributions
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 6);
}

export function predictSingleText(
  text: string,
  modelKey: 'logistic_regression' | 'multinomial_nb',
  model: LogisticRegressionModel | MultinomialNBModel,
  vectorizer: FittedVectorizer,
  removeStopwords = true,
  preserveNegations = true
): PredictionResult {
  if (!text || !text.trim()) {
    throw new Error('Please enter a product review before predicting sentiment.');
  }

  const prep = cleanText(text, removeStopwords, preserveNegations);
  if (!prep.cleaned) {
    throw new Error('No meaningful words remained after text preprocessing. Try a longer review.');
  }

  const [vec] = transformTfidf(vectorizer, [prep.cleaned]);
  const [negProb, posProb] = predictProbaRow(modelKey, model, vec);
  const sentiment: 'positive' | 'negative' = posProb >= 0.5 ? 'positive' : 'negative';
  const confidence = sentiment === 'positive' ? posProb : negProb;
  const topTerms = explainPrediction(modelKey, model, vectorizer, vec);
  const topWords = topTerms.slice(0, 3).map((t) => t.term);

  const explanation =
    topWords.length > 0
      ? `Classified as ${sentiment} (${(confidence * 100).toFixed(1)}% probability) primarily driven by weighted terms: ${topWords.join(', ')}.`
      : 'None of the cleaned tokens matched the training vocabulary; prediction reflects the learned class prior.';

  return {
    originalText: text,
    cleanedText: prep.cleaned,
    sentiment,
    confidence: Number(confidence.toFixed(4)),
    positiveProbability: Number(posProb.toFixed(4)),
    negativeProbability: Number(negProb.toFixed(4)),
    modelUsed: modelKey === 'logistic_regression' ? 'Logistic Regression' : 'Multinomial Naive Bayes',
    modelKey,
    explanation,
    topTerms,
  };
}

export function predictBatchTexts(
  texts: string[],
  modelKey: 'logistic_regression' | 'multinomial_nb',
  model: LogisticRegressionModel | MultinomialNBModel,
  vectorizer: FittedVectorizer,
  removeStopwords = true,
  preserveNegations = true
): BatchPredictionRow[] {
  const results: BatchPredictionRow[] = [];
  for (let i = 0; i < texts.length; i++) {
    const raw = texts[i] !== null && texts[i] !== undefined ? String(texts[i]).trim() : '';
    if (!raw) continue;
    const prep = cleanText(raw, removeStopwords, preserveNegations);
    if (!prep.cleaned) {
      results.push({
        rowIndex: i + 1,
        reviewText: raw,
        cleanedText: '',
        sentiment: 'skipped',
        confidence: 0,
        positiveProbability: 0,
        negativeProbability: 0,
      });
      continue;
    }

    const [vec] = transformTfidf(vectorizer, [prep.cleaned]);
    const [negProb, posProb] = predictProbaRow(modelKey, model, vec);
    const sentiment: 'positive' | 'negative' = posProb >= 0.5 ? 'positive' : 'negative';
    const conf = sentiment === 'positive' ? posProb : negProb;

    results.push({
      rowIndex: i + 1,
      reviewText: raw,
      cleanedText: prep.cleaned,
      sentiment,
      confidence: Number(conf.toFixed(4)),
      positiveProbability: Number(posProb.toFixed(4)),
      negativeProbability: Number(negProb.toFixed(4)),
    });
  }
  return results;
}
