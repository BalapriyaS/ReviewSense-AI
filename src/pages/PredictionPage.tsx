import { useEffect, useRef, useState } from 'react';
import {
  BrainCircuit,
  Download,
  Loader2,
  Send,
  Upload,
} from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';
import type {
  BatchPredictionResponse,
  ModelKey,
  NavPage,
  PredictionResult,
  TrainingState,
} from '../types/ml';

interface PredictionPageProps {
  training: TrainingState;
  onNavigate: (page: NavPage) => void;
  onNotify: (kind: 'success' | 'error', message: string) => void;
}

export function PredictionPage({ training, onNavigate, onNotify }: PredictionPageProps) {
  const [activeTab, setActiveTab] = useState<'single' | 'batch'>('single');
  const [modelKey, setModelKey] = useState<ModelKey>(training.selectedModel);
  const [reviewText, setReviewText] = useState('');
  const [predicting, setPredicting] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);

  useEffect(() => {
    setModelKey(training.selectedModel);
  }, [training.selectedModel]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);

  if (!training.trained) {
    return (
      <EmptyState
        icon={<BrainCircuit className="h-5 w-5" />}
        title="Train a model before predicting"
        description="Predictions always come from your trained Logistic Regression or Multinomial Naive Bayes model and fitted TF-IDF vectorizer."
        actionLabel="Go to Model Training"
        onAction={() => onNavigate('training')}
      />
    );
  }

  const handlePredictSingle = async () => {
    if (!reviewText.trim()) {
      onNotify('error', 'Enter a product review before predicting sentiment.');
      return;
    }
    setPredicting(true);
    try {
      const res = await api.predictSingle(reviewText, modelKey);
      setResult(res);
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Prediction failed.');
    } finally {
      setPredicting(false);
    }
  };

  const handleBatchFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      onNotify('error', 'Please upload a valid .csv file for batch prediction.');
      return;
    }
    setBatchLoading(true);
    try {
      const csvContent = await file.text();
      const res = await api.predictBatch({
        filename: file.name,
        csvContent,
        modelKey,
      });
      setBatchResult(res);
      onNotify('success', `Predicted sentiment for ${res.total.toLocaleString()} reviews.`);
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Batch prediction failed.');
    } finally {
      setBatchLoading(false);
    }
  };

  const handleDownloadCsv = () => {
    if (!batchResult) return;
    const blob = new Blob([batchResult.csvDownload], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'reviewsense_predictions.csv';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-[#172033]">Sentiment Prediction</h2>
          <p className="mt-1 text-sm text-[#64748B]">
            Classify new Amazon reviews through the exact preprocessing pipeline, TF-IDF vectorizer, and trained model.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-[#64748B]">
            <span>Model</span>
            <select
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value as ModelKey)}
              className="rounded-md border border-[#E5EAF1] bg-white px-3 py-1.5 text-xs font-medium text-[#172033] focus:border-[#3659C9] focus:outline-none"
            >
              <option value="logistic_regression">Logistic Regression</option>
              <option value="multinomial_nb">Multinomial Naive Bayes</option>
            </select>
          </label>
        </div>
      </div>

      {/* Mode tabs */}
      <div className="flex items-center gap-1 rounded-md bg-[#F1F5F9] p-1 w-fit">
        <button
          type="button"
          onClick={() => setActiveTab('single')}
          className={`rounded px-3.5 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
            activeTab === 'single' ? 'bg-white text-[#172033] shadow-xs' : 'text-[#64748B] hover:text-[#172033]'
          }`}
        >
          Single Review
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('batch')}
          className={`rounded px-3.5 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
            activeTab === 'batch' ? 'bg-white text-[#172033] shadow-xs' : 'text-[#64748B] hover:text-[#172033]'
          }`}
        >
          Batch CSV Prediction
        </button>
      </div>

      {activeTab === 'single' ? (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
          {/* Input panel */}
          <div className="bg-white border border-[#E5EAF1] rounded-lg p-6 space-y-4">
            <label className="block">
              <span className="text-sm font-semibold text-[#172033]">Product review text</span>
              <textarea
                rows={6}
                value={reviewText}
                onChange={(e) => setReviewText(e.target.value)}
                placeholder="Example: The product quality is excellent. I am very satisfied with this purchase."
                className="mt-2 w-full rounded-md border border-[#E5EAF1] bg-[#F8FAFC] p-3 text-sm leading-relaxed text-[#172033] placeholder:text-[#94A3B8] focus:border-[#3659C9] focus:bg-white focus:outline-none resize-y"
              />
            </label>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => {
                  setReviewText('');
                  setResult(null);
                }}
                className="text-xs font-medium text-[#64748B] hover:text-[#172033] cursor-pointer"
              >
                Clear input
              </button>

              <button
                type="button"
                onClick={handlePredictSingle}
                disabled={predicting}
                className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
              >
                {predicting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                <span>Predict Sentiment</span>
              </button>
            </div>
          </div>

          {/* Result panel */}
          <div className="bg-white border border-[#E5EAF1] rounded-lg p-6">
            {!result ? (
              <div className="py-12 text-center">
                <p className="text-sm font-medium text-[#172033]">Prediction output will appear here</p>
                <p className="mt-1.5 text-xs text-[#64748B] max-w-xs mx-auto">
                  Enter a review and run inference to view predicted sentiment, class probabilities, and contributing TF-IDF terms.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="flex flex-wrap items-baseline justify-between gap-2 pb-4 border-b border-[#E5EAF1]">
                  <div>
                    <p className="text-xs font-medium text-[#64748B]">Predicted sentiment</p>
                    <p
                      className={`mt-1 text-2xl font-semibold uppercase tracking-tight ${
                        result.sentiment === 'positive' ? 'text-[#16865B]' : 'text-[#B93842]'
                      }`}
                    >
                      {result.sentiment}
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-xs text-[#64748B]">Confidence</p>
                    <p className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#172033]">
                      {(result.confidence * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>

                {/* Probability bar */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs tabular-nums">
                    <span className="font-medium text-[#16865B]">
                      Positive {(result.positiveProbability * 100).toFixed(1)}%
                    </span>
                    <span className="font-medium text-[#B93842]">
                      Negative {(result.negativeProbability * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[#E5EAF1]">
                    <div
                      className="bg-[#16865B] transition-all duration-200"
                      style={{ width: `${result.positiveProbability * 100}%` }}
                    />
                    <div
                      className="bg-[#D94B55] transition-all duration-200"
                      style={{ width: `${result.negativeProbability * 100}%` }}
                    />
                  </div>
                  <p className="text-xs text-[#64748B]">
                    Model used: <span className="font-medium text-[#172033]">{result.modelUsed}</span>
                  </p>
                </div>

                <div className="space-y-1.5 pt-3 border-t border-[#E5EAF1]">
                  <p className="text-xs font-medium text-[#172033]">Explanation</p>
                  <p className="text-xs leading-relaxed text-[#64748B]">{result.explanation}</p>
                </div>

                <div className="space-y-1.5 pt-3 border-t border-[#E5EAF1]">
                  <p className="text-xs font-medium text-[#172033]">Preprocessed tokens</p>
                  <p className="font-mono text-[11.5px] text-[#3659C9] break-words">
                    {result.cleanedText}
                  </p>
                </div>

                {result.topTerms.length > 0 && (
                  <div className="space-y-2 pt-3 border-t border-[#E5EAF1]">
                    <p className="text-xs font-medium text-[#172033]">Top contributing TF-IDF terms</p>
                    <div className="divide-y divide-[#E5EAF1] border border-[#E5EAF1] rounded-md">
                      {result.topTerms.map((term) => (
                        <div
                          key={term.term}
                          className="flex items-center justify-between px-3 py-1.5 text-xs font-mono"
                        >
                          <span className="text-[#172033]">{term.term}</span>
                          <span
                            className={`tabular-nums ${
                              term.direction === 'positive' ? 'text-[#16865B]' : 'text-[#B93842]'
                            }`}
                          >
                            {term.contribution >= 0 ? '+' : ''}
                            {term.contribution.toFixed(4)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="bg-white border border-dashed border-[#CBD5E1] rounded-lg px-6 py-8 text-center">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleBatchFile(file);
                e.target.value = '';
              }}
            />
            <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-lg bg-[#F1F5F9] text-[#3659C9]">
              {batchLoading ? <Loader2 className="h-5 w-5 animate-spin" /> : <Upload className="h-5 w-5" />}
            </div>
            <p className="mt-3 text-sm font-medium text-[#172033]">
              Upload a CSV of new product reviews for batch classification
            </p>
            <p className="mt-1 text-xs text-[#64748B]">
              Uses the selected trained model ({modelKey === 'logistic_regression' ? 'Logistic Regression' : 'Multinomial Naive Bayes'}).
            </p>
            <button
              type="button"
              disabled={batchLoading}
              onClick={() => fileInputRef.current?.click()}
              className="mt-4 inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
            >
              <span>Select CSV File</span>
            </button>
          </div>

          {batchResult && (
            <div className="bg-white border border-[#E5EAF1] rounded-lg overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 border-b border-[#E5EAF1]">
                <div className="text-xs text-[#64748B] tabular-nums">
                  <span className="font-semibold text-[#172033]">{batchResult.total} rows scored</span>
                  {' · '}
                  <span className="text-[#16865B]">{batchResult.positiveCount} positive</span>
                  {' · '}
                  <span className="text-[#B93842]">{batchResult.negativeCount} negative</span>
                  {batchResult.skippedCount > 0 && ` · ${batchResult.skippedCount} skipped`}
                  {' · '}Column: <span className="font-mono text-[#172033]">{batchResult.textColumn}</span>
                </div>

                <button
                  type="button"
                  onClick={handleDownloadCsv}
                  className="inline-flex items-center gap-2 rounded-md border border-[#E5EAF1] bg-white px-3.5 py-1.5 text-xs font-medium text-[#172033] hover:bg-[#F8FAFC] whitespace-nowrap cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[#64748B]" />
                  <span>Download Results CSV</span>
                </button>
              </div>

              <div className="overflow-x-auto max-h-[420px] clean-scroll">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-[#F8FAFC] border-b border-[#E5EAF1] text-[#64748B]">
                    <tr>
                      <th className="px-5 py-2.5 w-14">#</th>
                      <th className="px-5 py-2.5">Review</th>
                      <th className="px-5 py-2.5 w-28">Sentiment</th>
                      <th className="px-5 py-2.5 w-28 text-right">Confidence</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E5EAF1]">
                    {batchResult.results.map((row) => (
                      <tr key={row.rowIndex} className="hover:bg-[#F8FAFC]">
                        <td className="px-5 py-2.5 font-mono text-[#64748B] tabular-nums">{row.rowIndex}</td>
                        <td className="px-5 py-2.5 text-[#172033] max-w-lg">
                          <p className="line-clamp-2 leading-relaxed">{row.reviewText}</p>
                        </td>
                        <td
                          className={`px-5 py-2.5 font-semibold uppercase ${
                            row.sentiment === 'positive'
                              ? 'text-[#16865B]'
                              : row.sentiment === 'negative'
                                ? 'text-[#B93842]'
                                : 'text-[#64748B]'
                          }`}
                        >
                          {row.sentiment}
                        </td>
                        <td className="px-5 py-2.5 text-right font-mono text-[#172033] tabular-nums">
                          {row.sentiment === 'skipped' ? '—' : `${(row.confidence * 100).toFixed(1)}%`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
