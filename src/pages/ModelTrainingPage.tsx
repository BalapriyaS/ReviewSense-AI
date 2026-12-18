import { useState } from 'react';
import { ArrowRight, Binary, Check, Loader2, Play } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';
import type {
  EvaluationsMap,
  ModelKey,
  NavPage,
  TfidfMetadata,
  TrainingState,
} from '../types/ml';

interface ModelTrainingPageProps {
  tfidf: TfidfMetadata | null;
  training: TrainingState;
  evaluations: EvaluationsMap | null;
  onUpdated: () => Promise<void>;
  onNavigate: (page: NavPage) => void;
  onNotify: (kind: 'success' | 'error', message: string) => void;
}

export function ModelTrainingPage({
  tfidf,
  training,
  evaluations,
  onUpdated,
  onNavigate,
  onNotify,
}: ModelTrainingPageProps) {
  const [cValue, setCValue] = useState(training.configs?.logistic_regression.C ?? 1.0);
  const [maxIter, setMaxIter] = useState(training.configs?.logistic_regression.maxIter ?? 1000);
  const [alphaValue, setAlphaValue] = useState(training.configs?.multinomial_nb.alpha ?? 1.0);
  const [trainingNow, setTrainingNow] = useState(false);
  const [selecting, setSelecting] = useState<ModelKey | null>(null);

  if (!tfidf) {
    return (
      <EmptyState
        icon={<Binary className="h-5 w-5" />}
        title="TF-IDF features required before training"
        description="Split the dataset and extract numerical TF-IDF features first so both classifiers can train on identical training matrices."
        actionLabel="Go to Feature Extraction"
        onAction={() => onNavigate('tfidf')}
      />
    );
  }

  const handleTrain = async () => {
    setTrainingNow(true);
    try {
      const res = await api.trainModels({
        cValue,
        alphaValue,
        maxIter,
        randomState: tfidf.randomState,
      });
      await onUpdated();
      const lrAcc = (res.evaluations.logistic_regression.accuracy * 100).toFixed(1);
      const nbAcc = (res.evaluations.multinomial_nb.accuracy * 100).toFixed(1);
      onNotify(
        'success',
        `Both models trained. Test accuracy — Logistic Regression: ${lrAcc}%, Naive Bayes: ${nbAcc}%.`
      );
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Model training failed.');
    } finally {
      setTrainingNow(false);
    }
  };

  const handleSelectModel = async (key: ModelKey) => {
    setSelecting(key);
    try {
      await api.selectModel(key);
      await onUpdated();
      onNotify(
        'success',
        `Active model set to ${key === 'logistic_regression' ? 'Logistic Regression' : 'Multinomial Naive Bayes'}.`
      );
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Could not change selected model.');
    } finally {
      setSelecting(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-[#172033]">Model Training</h2>
          <p className="mt-1 text-sm text-[#64748B]">
            Train and store both Logistic Regression and Multinomial Naive Bayes on the TF-IDF training split.
          </p>
        </div>

        <button
          type="button"
          onClick={handleTrain}
          disabled={trainingNow}
          className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
        >
          {trainingNow ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
          <span>{training.trained ? 'Retrain Both Models' : 'Train Both Models'}</span>
        </button>
      </div>

      {/* Train/test split overview */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
          <p className="text-xs text-[#64748B]">Training samples</p>
          <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
            {tfidf.trainSamples.toLocaleString()}
          </p>
          <p className="mt-1 text-[11.5px] text-[#64748B] tabular-nums">
            {tfidf.trainPositive} pos · {tfidf.trainNegative} neg
          </p>
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
          <p className="text-xs text-[#64748B]">Testing samples</p>
          <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
            {tfidf.testSamples.toLocaleString()}
          </p>
          <p className="mt-1 text-[11.5px] text-[#64748B] tabular-nums">
            {tfidf.testPositive} pos · {tfidf.testNegative} neg
          </p>
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
          <p className="text-xs text-[#64748B]">Split strategy</p>
          <p className="mt-1 text-xl font-semibold text-[#172033]">
            {tfidf.stratified ? 'Stratified' : 'Random'}
          </p>
          <p className="mt-1 text-[11.5px] font-mono text-[#64748B] tabular-nums">
            random_state={tfidf.randomState}
          </p>
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
          <p className="text-xs text-[#64748B]">Training status</p>
          <p
            className={`mt-1 text-xl font-semibold ${
              training.trained ? 'text-[#16865B]' : 'text-[#64748B]'
            }`}
          >
            {training.trained ? 'Complete' : 'Pending'}
          </p>
          <p className="mt-1 text-[11.5px] text-[#64748B] truncate">
            {training.trainedAt
              ? `Updated ${new Date(training.trainedAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
              : 'Not run yet'}
          </p>
        </div>
      </div>

      {/* Model configuration cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Logistic Regression */}
        <div
          className={`bg-white border rounded-lg p-6 flex flex-col justify-between gap-5 ${
            training.trained && training.selectedModel === 'logistic_regression'
              ? 'border-[#3659C9]'
              : 'border-[#E5EAF1]'
          }`}
        >
          <div className="space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-[#172033]">Logistic Regression</h3>
                <p className="mt-1 text-xs leading-relaxed text-[#64748B]">
                  Linear discriminative model optimizing L2-regularized binary cross-entropy. Well-suited
                  for high-dimensional sparse TF-IDF matrices.
                </p>
              </div>
              {training.trained && training.selectedModel === 'logistic_regression' && (
                <span className="inline-flex items-center gap-1 text-xs font-medium text-[#3659C9] shrink-0">
                  <Check className="h-3.5 w-3.5" />
                  Selected
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-4 pt-3 border-t border-[#E5EAF1]">
              <label className="block">
                <span className="text-xs font-medium text-[#172033]">Inverse regularization (C)</span>
                <input
                  type="number"
                  min={0.01}
                  max={100}
                  step={0.1}
                  value={cValue}
                  onChange={(e) => setCValue(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="text-xs font-medium text-[#172033]">Max iterations</span>
                <input
                  type="number"
                  min={100}
                  max={5000}
                  step={100}
                  value={maxIter}
                  onChange={(e) => setMaxIter(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
                />
              </label>
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 pt-4 border-t border-[#E5EAF1]">
            <div className="text-xs text-[#64748B] tabular-nums">
              {evaluations ? (
                <span>
                  Test accuracy:{' '}
                  <strong className="font-mono text-[#172033]">
                    {(evaluations.logistic_regression.accuracy * 100).toFixed(1)}%
                  </strong>
                  {' · '}F1{' '}
                  <span className="font-mono text-[#172033]">
                    {(evaluations.logistic_regression.f1Score * 100).toFixed(1)}%
                  </span>
                </span>
              ) : (
                <span>Train to compute metrics</span>
              )}
            </div>

            {training.trained && (
              <button
                type="button"
                disabled={training.selectedModel === 'logistic_regression' || selecting === 'logistic_regression'}
                onClick={() => handleSelectModel('logistic_regression')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  training.selectedModel === 'logistic_regression'
                    ? 'bg-[#EEF2FF] text-[#3659C9] cursor-default'
                    : 'border border-[#E5EAF1] bg-white text-[#172033] hover:bg-[#F8FAFC]'
                }`}
              >
                {training.selectedModel === 'logistic_regression' ? 'Active Model' : 'Use for Prediction'}
              </button>
            )}
          </div>
        </div>

        {/* Multinomial Naive Bayes */}
        <div
          className={`bg-white border rounded-lg p-6 flex flex-col justify-between gap-5 ${
            training.trained && training.selectedModel === 'multinomial_nb'
              ? 'border-[#3659C9]'
              : 'border-[#E5EAF1]'
          }`}
        >
          <div className="space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-base font-semibold text-[#172033]">Multinomial Naive Bayes</h3>
                <p className="mt-1 text-xs leading-relaxed text-[#64748B]">
                  Probabilistic generative classifier applying Laplace smoothing in log-space. Fast,
                  interpretable baseline for text classification tasks.
                </p>
              </div>
              {training.trained && training.selectedModel === 'multinomial_nb' && (
                <span className="inline-flex items-center gap-1 text-xs font-medium text-[#3659C9] shrink-0">
                  <Check className="h-3.5 w-3.5" />
                  Selected
                </span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-4 pt-3 border-t border-[#E5EAF1]">
              <label className="block">
                <span className="text-xs font-medium text-[#172033]">Smoothing (alpha)</span>
                <input
                  type="number"
                  min={0.01}
                  max={100}
                  step={0.1}
                  value={alphaValue}
                  onChange={(e) => setAlphaValue(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
                />
              </label>

              <div className="flex flex-col justify-end pb-2">
                <span className="text-xs font-medium text-[#172033]">Class prior</span>
                <span className="mt-1 text-xs text-[#64748B]">Learned from training split</span>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 pt-4 border-t border-[#E5EAF1]">
            <div className="text-xs text-[#64748B] tabular-nums">
              {evaluations ? (
                <span>
                  Test accuracy:{' '}
                  <strong className="font-mono text-[#172033]">
                    {(evaluations.multinomial_nb.accuracy * 100).toFixed(1)}%
                  </strong>
                  {' · '}F1{' '}
                  <span className="font-mono text-[#172033]">
                    {(evaluations.multinomial_nb.f1Score * 100).toFixed(1)}%
                  </span>
                </span>
              ) : (
                <span>Train to compute metrics</span>
              )}
            </div>

            {training.trained && (
              <button
                type="button"
                disabled={training.selectedModel === 'multinomial_nb' || selecting === 'multinomial_nb'}
                onClick={() => handleSelectModel('multinomial_nb')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  training.selectedModel === 'multinomial_nb'
                    ? 'bg-[#EEF2FF] text-[#3659C9] cursor-default'
                    : 'border border-[#E5EAF1] bg-white text-[#172033] hover:bg-[#F8FAFC]'
                }`}
              >
                {training.selectedModel === 'multinomial_nb' ? 'Active Model' : 'Use for Prediction'}
              </button>
            )}
          </div>
        </div>
      </div>

      {training.trained && (
        <div className="flex flex-wrap justify-end gap-3">
          <button
            type="button"
            onClick={() => onNavigate('evaluation')}
            className="inline-flex items-center gap-2 rounded-md border border-[#E5EAF1] bg-white px-4 py-2 text-sm font-medium text-[#172033] hover:bg-[#F8FAFC] whitespace-nowrap cursor-pointer"
          >
            <span>View Evaluation Metrics</span>
          </button>
          <button
            type="button"
            onClick={() => onNavigate('prediction')}
            className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] whitespace-nowrap cursor-pointer"
          >
            <span>Go to Sentiment Prediction</span>
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      )}
    </div>
  );
}
