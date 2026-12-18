import { useCallback, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { Layout } from './components/Layout';
import { ToastStack, type ToastNotice } from './components/Toast';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { ModelTrainingPage } from './pages/ModelTrainingPage';
import { OverviewPage } from './pages/OverviewPage';
import { PredictionPage } from './pages/PredictionPage';
import { PreprocessingPage } from './pages/PreprocessingPage';
import { TfidfPage } from './pages/TfidfPage';
import { api } from './services/api';
import type { AppStateResponse, NavPage } from './types/ml';

const INITIAL_STATE: AppStateResponse = {
  dataset: null,
  preprocessing: null,
  preprocessingComparisons: [],
  tfidf: null,
  training: {
    trained: false,
    trainedAt: null,
    configs: null,
    selectedModel: 'logistic_regression',
    trainSamples: 0,
    testSamples: 0,
  },
  evaluations: null,
  activity: [],
};

export default function App() {
  const [activePage, setActivePage] = useState<NavPage>('overview');
  const [appState, setAppState] = useState<AppStateResponse>(INITIAL_STATE);
  const [loading, setLoading] = useState(true);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [notices, setNotices] = useState<ToastNotice[]>([]);

  const notify = useCallback((kind: 'success' | 'error', message: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    setNotices((prev) => [...prev.slice(-3), { id, kind, message }]);
    setTimeout(() => {
      setNotices((prev) => prev.filter((item) => item.id !== id));
    }, 5000);
  }, []);

  const dismissNotice = useCallback((id: string) => {
    setNotices((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const refreshState = useCallback(async () => {
    try {
      const data = await api.getState();
      setAppState(data);
      setBackendError(null);
    } catch (err) {
      setBackendError(
        err instanceof Error
          ? err.message
          : 'Unable to connect to the ReviewSense AI backend server.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  const stepStatus = {
    dataset: Boolean(appState.dataset),
    preprocessing: Boolean(appState.preprocessing),
    tfidf: Boolean(appState.tfidf),
    training: appState.training.trained,
    evaluation: Boolean(appState.evaluations),
  };

  return (
    <Layout activePage={activePage} onNavigate={setActivePage} stepStatus={stepStatus}>
      {backendError && (
        <div className="mb-6 rounded-lg border border-[#D94B55]/35 bg-white px-4 py-3 text-sm text-[#B93842] flex items-center justify-between gap-4">
          <span>{backendError}</span>
          <button
            type="button"
            onClick={() => void refreshState()}
            className="text-xs font-medium text-[#172033] underline whitespace-nowrap cursor-pointer"
          >
            Retry
          </button>
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center py-24 text-sm text-[#64748B] gap-2">
          <Loader2 className="h-4 w-4 animate-spin text-[#3659C9]" />
          <span>Loading workspace…</span>
        </div>
      ) : (
        <>
          {activePage === 'overview' && (
            <OverviewPage state={appState} onNavigate={setActivePage} />
          )}
          {activePage === 'dataset' && (
            <DatasetExplorerPage
              dataset={appState.dataset}
              onDatasetChanged={refreshState}
              onNavigate={setActivePage}
              onNotify={notify}
            />
          )}
          {activePage === 'preprocessing' && (
            <PreprocessingPage
              dataset={appState.dataset}
              stats={appState.preprocessing}
              comparisons={appState.preprocessingComparisons}
              onUpdated={refreshState}
              onNavigate={setActivePage}
              onNotify={notify}
            />
          )}
          {activePage === 'tfidf' && (
            <TfidfPage
              preprocessing={appState.preprocessing}
              tfidf={appState.tfidf}
              onUpdated={refreshState}
              onNavigate={setActivePage}
              onNotify={notify}
            />
          )}
          {activePage === 'training' && (
            <ModelTrainingPage
              tfidf={appState.tfidf}
              training={appState.training}
              evaluations={appState.evaluations}
              onUpdated={refreshState}
              onNavigate={setActivePage}
              onNotify={notify}
            />
          )}
          {activePage === 'prediction' && (
            <PredictionPage
              training={appState.training}
              onNavigate={setActivePage}
              onNotify={notify}
            />
          )}
          {activePage === 'evaluation' && (
            <EvaluationPage evaluations={appState.evaluations} onNavigate={setActivePage} />
          )}
        </>
      )}

      <ToastStack notices={notices} onDismiss={dismissNotice} />
    </Layout>
  );
}
