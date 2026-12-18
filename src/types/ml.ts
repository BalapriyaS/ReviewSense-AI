export type NavPage =
  | 'overview'
  | 'dataset'
  | 'preprocessing'
  | 'tfidf'
  | 'training'
  | 'prediction'
  | 'evaluation';

export type ModelKey = 'logistic_regression' | 'multinomial_nb';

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

export interface LabeledRow {
  rowIndex: number;
  reviewText: string;
  rawLabel: string;
  sentiment: 'positive' | 'negative';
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

export interface PreprocessingComparison {
  index: number;
  original: string;
  cleaned: string;
  wordsBefore: number;
  wordsAfter: number;
  removedCount: number;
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

export interface EvaluationsMap {
  logistic_regression: ModelEvaluationResult;
  multinomial_nb: ModelEvaluationResult;
}

export interface TrainingState {
  trained: boolean;
  trainedAt: string | null;
  configs: {
    logistic_regression: {
      name: string;
      C: number;
      maxIter: number;
      randomState: number;
      solver: string;
    };
    multinomial_nb: {
      name: string;
      alpha: number;
      fitPrior: boolean;
    };
  } | null;
  selectedModel: ModelKey;
  trainSamples: number;
  testSamples: number;
}

export interface ActivityEntry {
  id: string;
  action: string;
  detail: string;
  timestamp: string;
}

export interface AppStateResponse {
  dataset: DatasetSummary | null;
  preprocessing: PreprocessingStats | null;
  preprocessingComparisons: PreprocessingComparison[];
  tfidf: TfidfMetadata | null;
  training: TrainingState;
  evaluations: EvaluationsMap | null;
  activity: ActivityEntry[];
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
  modelKey: ModelKey;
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

export interface BatchPredictionResponse {
  textColumn: string;
  modelKey: ModelKey;
  modelUsed: string;
  total: number;
  positiveCount: number;
  negativeCount: number;
  skippedCount: number;
  results: BatchPredictionRow[];
  csvDownload: string;
}
