import { ArrowRight, BarChart3, Database, Download } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { AppStateResponse, NavPage } from '../types/ml';

interface OverviewPageProps {
  state: AppStateResponse;
  onNavigate: (page: NavPage) => void;
}

export function OverviewPage({ state, onNavigate }: OverviewPageProps) {
  const { dataset, preprocessing, tfidf, training, evaluations, activity } = state;

  const selectedModelEval = evaluations ? evaluations[training.selectedModel] : null;
  const currentModelName = training.trained
    ? training.selectedModel === 'logistic_regression'
      ? 'Logistic Regression'
      : 'Multinomial Naive Bayes'
    : 'Not trained yet';

  const sentimentData = dataset
    ? [
        { name: 'Positive', count: dataset.positiveCount, pct: dataset.positivePct, fill: '#16865B' },
        { name: 'Negative', count: dataset.negativeCount, pct: dataset.negativePct, fill: '#D94B55' },
      ]
    : [];

  const workflowSteps: Array<{
    label: string;
    detail: string;
    done: boolean;
    page: NavPage;
  }> = [
    {
      label: 'Dataset Upload',
      detail: dataset ? `${dataset.validLabeledRows.toLocaleString()} valid rows` : 'Pending CSV',
      done: Boolean(dataset),
      page: 'dataset',
    },
    {
      label: 'Text Cleaning',
      detail: preprocessing ? `${preprocessing.reductionPct}% noise removed` : 'Pending NLP',
      done: Boolean(preprocessing),
      page: 'preprocessing',
    },
    {
      label: 'TF-IDF',
      detail: tfidf ? `${tfidf.vocabularySize.toLocaleString()} features` : 'Pending split',
      done: Boolean(tfidf),
      page: 'tfidf',
    },
    {
      label: 'Model Training',
      detail: training.trained ? 'LR & MNB ready' : 'Untrained',
      done: training.trained,
      page: 'training',
    },
    {
      label: 'Prediction',
      detail: training.trained ? 'Ready for input' : 'Needs model',
      done: training.trained,
      page: 'prediction',
    },
    {
      label: 'Evaluation',
      detail: selectedModelEval ? `${(selectedModelEval.accuracy * 100).toFixed(1)}% accuracy` : 'No metrics yet',
      done: Boolean(evaluations),
      page: 'evaluation',
    },
  ];

  return (
    <div className="space-y-8">
      {/* Intro & objective */}
      <section className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-5 pb-6 border-b border-[#E5EAF1]">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-[#3659C9]">
            Amazon Product Review Sentiment Analysis
          </p>
          <h2 className="mt-1.5 text-2xl sm:text-[28px] font-semibold tracking-tight text-[#172033] leading-tight text-balance">
            Turning Customer Feedback into Meaningful Insights.
          </h2>
          <p className="mt-2.5 text-sm leading-relaxed text-[#64748B]">
            Online shopping platforms receive thousands of reviews daily. ReviewSense AI automates
            binary sentiment classification using NLTK-style text preprocessing, leakage-free TF-IDF
            vectorization, Logistic Regression, and Multinomial Naive Bayes.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate(dataset ? (training.trained ? 'prediction' : 'training') : 'dataset')}
            className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-[#2B49AA] whitespace-nowrap cursor-pointer"
          >
            <span>
              {!dataset
                ? 'Upload Dataset'
                : !training.trained
                  ? 'Continue Pipeline'
                  : 'Predict Sentiment'}
            </span>
            <ArrowRight className="h-4 w-4" />
          </button>
          {!dataset && (
            <a
              href="/api/sample-csv"
              download="sample_reviews_format.csv"
              className="inline-flex items-center gap-2 rounded-md border border-[#E5EAF1] bg-white px-4 py-2 text-sm font-medium text-[#172033] transition-colors hover:bg-[#F8FAFC] whitespace-nowrap"
            >
              <Download className="h-4 w-4 text-[#64748B]" />
              <span>Sample CSV Format</span>
            </a>
          )}
        </div>
      </section>

      {/* Primary KPI row (calculated from real state only) */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-[#E5EAF1] rounded-lg p-5">
          <p className="text-xs font-medium text-[#64748B]">Reviews processed</p>
          <p className="mt-2 text-2xl font-semibold text-[#172033] font-mono tabular-nums">
            {dataset ? dataset.validLabeledRows.toLocaleString() : '—'}
          </p>
          <p className="mt-1.5 text-xs text-[#64748B]">
            {dataset ? `${dataset.filename}` : 'No dataset uploaded'}
          </p>
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-5">
          <p className="text-xs font-medium text-[#64748B]">Positive reviews</p>
          <p className="mt-2 text-2xl font-semibold text-[#16865B] font-mono tabular-nums">
            {dataset ? dataset.positiveCount.toLocaleString() : '—'}
          </p>
          <p className="mt-1.5 text-xs text-[#64748B] tabular-nums">
            {dataset ? `${dataset.positivePct}% of valid rows` : 'Awaiting upload'}
          </p>
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-5">
          <p className="text-xs font-medium text-[#64748B]">Negative reviews</p>
          <p className="mt-2 text-2xl font-semibold text-[#B93842] font-mono tabular-nums">
            {dataset ? dataset.negativeCount.toLocaleString() : '—'}
          </p>
          <p className="mt-1.5 text-xs text-[#64748B] tabular-nums">
            {dataset ? `${dataset.negativePct}% of valid rows` : 'Awaiting upload'}
          </p>
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-5">
          <p className="text-xs font-medium text-[#64748B]">Latest test accuracy</p>
          <p className="mt-2 text-2xl font-semibold text-[#172033] font-mono tabular-nums">
            {selectedModelEval ? `${(selectedModelEval.accuracy * 100).toFixed(1)}%` : '—'}
          </p>
          <p className="mt-1.5 text-xs text-[#64748B] truncate">{currentModelName}</p>
        </div>
      </section>

      {/* Workflow progress strip */}
      <section className="bg-white border border-[#E5EAF1] rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h3 className="text-sm font-semibold text-[#172033]">Machine learning workflow</h3>
          <span className="text-xs text-[#64748B] tabular-nums">
            {workflowSteps.filter((s) => s.done).length} of {workflowSteps.length} steps ready
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          {workflowSteps.map((step, index) => (
            <button
              key={step.label}
              type="button"
              onClick={() => onNavigate(step.page)}
              className={`text-left rounded-md border px-3 py-2.5 transition-colors cursor-pointer ${
                step.done
                  ? 'border-[#16865B]/30 bg-[#16865B]/[0.04] hover:bg-[#16865B]/[0.08]'
                  : 'border-[#E5EAF1] bg-[#F8FAFC] hover:bg-white'
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="text-[11px] font-mono text-[#64748B] tabular-nums">0{index + 1}</span>
                <span className={`text-[11px] font-medium ${step.done ? 'text-[#16865B]' : 'text-[#64748B]'}`}>
                  {step.done ? 'Ready' : 'Pending'}
                </span>
              </div>
              <p className="mt-1 text-xs font-semibold text-[#172033] truncate">{step.label}</p>
              <p className="mt-0.5 text-[11px] text-[#64748B] truncate">{step.detail}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Distribution chart & recent activity */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-white border border-[#E5EAF1] rounded-lg p-6">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-5">
            <div>
              <h3 className="text-sm font-semibold text-[#172033]">Sentiment distribution</h3>
              <p className="mt-0.5 text-xs text-[#64748B]">
                Calculated directly from valid labeled rows in the uploaded CSV dataset.
              </p>
            </div>
            {dataset && (
              <div className="flex items-center gap-3 text-xs text-[#64748B] tabular-nums">
                <span>Positive {dataset.positivePct}%</span>
                <span aria-hidden="true">·</span>
                <span>Negative {dataset.negativePct}%</span>
              </div>
            )}
          </div>

          {dataset ? (
            <div className="h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={sentimentData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5EAF1" vertical={false} />
                  <XAxis
                    dataKey="name"
                    axisLine={{ stroke: '#E5EAF1' }}
                    tickLine={false}
                    tick={{ fill: '#172033', fontSize: 12, fontWeight: 500 }}
                  />
                  <YAxis
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#64748B', fontSize: 12 }}
                    allowDecimals={false}
                  />
                  <Tooltip
                    cursor={{ fill: '#F8FAFC' }}
                    contentStyle={{
                      backgroundColor: '#FFFFFF',
                      borderColor: '#E5EAF1',
                      borderRadius: '6px',
                      fontSize: '12px',
                      color: '#172033',
                    }}
                    formatter={(value: unknown, _name: unknown, item: { payload?: { pct?: number } }) => [
                      `${Number(value).toLocaleString()} reviews (${item.payload?.pct ?? 0}%)`,
                      'Count',
                    ]}
                  />
                  <Bar dataKey="count" radius={[4, 4, 0, 0]} maxBarSize={72}>
                    {sentimentData.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-[220px] flex-col items-center justify-center rounded-md border border-dashed border-[#CBD5E1] bg-[#F8FAFC] px-6 text-center">
              <Database className="h-6 w-6 text-[#94A3B8]" />
              <p className="mt-2.5 text-sm font-medium text-[#172033]">No dataset uploaded yet</p>
              <p className="mt-1 text-xs text-[#64748B] max-w-sm">
                Upload an Amazon product review CSV in Dataset Explorer to populate actual sentiment counts and charts.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('dataset')}
                className="mt-4 inline-flex items-center gap-1.5 text-xs font-medium text-[#3659C9] hover:text-[#2B49AA] cursor-pointer"
              >
                <span>Open Dataset Explorer</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>

        <div className="bg-white border border-[#E5EAF1] rounded-lg p-6 flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-4">
            <h3 className="text-sm font-semibold text-[#172033]">Recent activity</h3>
            <span className="text-xs text-[#64748B]">{activity.length > 0 ? `${activity.length} events` : 'Empty'}</span>
          </div>

          {activity.length === 0 ? (
            <div className="flex-1 flex flex-col items-center justify-center py-8 text-center">
              <BarChart3 className="h-5 w-5 text-[#94A3B8]" />
              <p className="mt-2 text-xs text-[#64748B] leading-relaxed">
                Actions you perform across upload, preprocessing, TF-IDF, training, and prediction will appear here.
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-[#E5EAF1] flex-1">
              {activity.slice(0, 6).map((item) => (
                <li key={item.id} className="py-2.5 first:pt-0 last:pb-0">
                  <p className="text-xs font-medium text-[#172033]">{item.action}</p>
                  <p className="mt-0.5 text-[11.5px] text-[#64748B] leading-snug">{item.detail}</p>
                  <p className="mt-0.5 text-[11px] font-mono text-[#94A3B8] tabular-nums">
                    {new Date(item.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>

      {/* Project objective note */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-4 border-t border-[#E5EAF1] text-xs leading-relaxed text-[#64748B]">
        <div>
          <h4 className="font-semibold text-[#172033] mb-1">Project objective</h4>
          <p>
            Build and evaluate a reproducible machine learning pipeline that automatically classifies
            product reviews into Positive or Negative customer sentiment.
          </p>
        </div>
        <div>
          <h4 className="font-semibold text-[#172033] mb-1">Leakage-free methodology</h4>
          <p>
            Datasets are split 80:20 (stratified) before fitting TF-IDF so test evaluations and
            confusion matrices reflect genuine generalization performance.
          </p>
        </div>
        <div>
          <h4 className="font-semibold text-[#172033] mb-1">Dual model architecture</h4>
          <p>
            Compares L2-regularized Logistic Regression against Laplace-smoothed Multinomial Naive
            Bayes on identical training and held-out test splits.
          </p>
        </div>
      </section>
    </div>
  );
}
