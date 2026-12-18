import type {
  AppStateResponse,
  BatchPredictionResponse,
  DatasetSummary,
  EvaluationsMap,
  LabeledRow,
  ModelKey,
  PredictionResult,
  PreprocessingComparison,
  PreprocessingStats,
  TfidfMetadata,
} from '../types/ml';

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(options?.headers ?? {}),
      },
    });
  } catch {
    throw new Error('Unable to reach the backend server. Verify the application server is running and try again.');
  }

  let data: Record<string, unknown> = {};
  try {
    data = (await response.json()) as Record<string, unknown>;
  } catch {
    if (!response.ok) {
      throw new Error(`Request failed with status ${response.status}.`);
    }
  }

  if (!response.ok) {
    const message = typeof data.error === 'string' ? data.error : typeof data.detail === 'string' ? data.detail : `Request failed (${response.status}).`;
    throw new Error(message);
  }
  return data as T;
}

export const api = {
  getState: () => requestJson<AppStateResponse>('/api/state'),

  uploadDataset: (filename: string, csvContent: string) =>
    requestJson<{ dataset: DatasetSummary; rows: LabeledRow[] }>('/api/dataset/upload', {
      method: 'POST',
      body: JSON.stringify({ filename, csvContent }),
    }),

  configureDataset: (payload: {
    textColumn: string;
    labelColumn: string;
    labelMode: 'sentiment' | 'rating';
    ratingPositiveMin: number;
    ratingNegativeMax: number;
    neutralPolicy: 'exclude' | 'positive' | 'negative';
  }) =>
    requestJson<{ dataset: DatasetSummary }>('/api/dataset/configure', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getDatasetRows: (params: { search: string; sentiment: string; page: number; pageSize: number }) => {
    const qs = new URLSearchParams({
      search: params.search,
      sentiment: params.sentiment,
      page: String(params.page),
      pageSize: String(params.pageSize),
    });
    return requestJson<{ rows: LabeledRow[]; total: number; page: number; pageSize: number }>(
      `/api/dataset/rows?${qs.toString()}`
    );
  },

  clearDataset: () =>
    requestJson<{ ok: boolean }>('/api/dataset/clear', {
      method: 'POST',
    }),

  runPreprocess: (payload: { removeStopwords: boolean; preserveNegations: boolean }) =>
    requestJson<{ stats: PreprocessingStats; comparisons: PreprocessingComparison[] }>('/api/preprocess', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  runTfidf: (payload: { maxFeatures: number; ngramMax: number; testSize: number; randomState: number }) =>
    requestJson<TfidfMetadata>('/api/tfidf', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  trainModels: (payload: { cValue: number; alphaValue: number; maxIter: number; randomState: number }) =>
    requestJson<{
      trained: boolean;
      trainedAt: string;
      selectedModel: ModelKey;
      evaluations: EvaluationsMap;
    }>('/api/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  selectModel: (modelKey: ModelKey) =>
    requestJson<{ selectedModel: ModelKey }>('/api/model/select', {
      method: 'POST',
      body: JSON.stringify({ modelKey }),
    }),

  predictSingle: (text: string, modelKey: ModelKey) =>
    requestJson<PredictionResult>('/api/predict', {
      method: 'POST',
      body: JSON.stringify({ text, modelKey }),
    }),

  predictBatch: (payload: { filename: string; csvContent: string; textColumn?: string; modelKey: ModelKey }) =>
    requestJson<BatchPredictionResponse>('/api/predict/batch', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
