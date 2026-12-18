import { BarChart3 } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EmptyState } from '../components/EmptyState';
import type { EvaluationsMap, ModelEvaluationResult, NavPage } from '../types/ml';

interface EvaluationPageProps {
  evaluations: EvaluationsMap | null;
  onNavigate: (page: NavPage) => void;
}

function ConfusionMatrixGrid({ evalResult }: { evalResult: ModelEvaluationResult }) {
  const { tn, fp, fn, tp } = evalResult.confusionMatrix;
  return (
    <div className="bg-white border border-[#E5EAF1] rounded-lg p-5">
      <div className="flex items-center justify-between gap-2 mb-4">
        <h3 className="text-sm font-semibold text-[#172033]">{evalResult.name}</h3>
        <span className="text-xs text-[#64748B] font-mono tabular-nums">
          n={evalResult.testSamples}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-2 text-center text-xs">
        <div />
        <div className="pb-1 font-medium text-[#64748B]">Pred Negative</div>
        <div className="pb-1 font-medium text-[#64748B]">Pred Positive</div>

        <div className="flex items-center justify-end pr-2 font-medium text-[#64748B]">
          Actual Neg
        </div>
        <div className="rounded-md border border-[#16865B]/30 bg-[#16865B]/[0.07] py-4 px-2">
          <p className="text-xl font-semibold font-mono text-[#16865B] tabular-nums">{tn}</p>
          <p className="mt-0.5 text-[11px] text-[#64748B]">True Neg</p>
        </div>
        <div className="rounded-md border border-[#D94B55]/30 bg-[#D94B55]/[0.06] py-4 px-2">
          <p className="text-xl font-semibold font-mono text-[#B93842] tabular-nums">{fp}</p>
          <p className="mt-0.5 text-[11px] text-[#64748B]">False Pos</p>
        </div>

        <div className="flex items-center justify-end pr-2 font-medium text-[#64748B]">
          Actual Pos
        </div>
        <div className="rounded-md border border-[#D94B55]/30 bg-[#D94B55]/[0.06] py-4 px-2">
          <p className="text-xl font-semibold font-mono text-[#B93842] tabular-nums">{fn}</p>
          <p className="mt-0.5 text-[11px] text-[#64748B]">False Neg</p>
        </div>
        <div className="rounded-md border border-[#16865B]/30 bg-[#16865B]/[0.07] py-4 px-2">
          <p className="text-xl font-semibold font-mono text-[#16865B] tabular-nums">{tp}</p>
          <p className="mt-0.5 text-[11px] text-[#64748B]">True Pos</p>
        </div>
      </div>
    </div>
  );
}

function ClassificationReportTable({ evalResult }: { evalResult: ModelEvaluationResult }) {
  const rows = [
    { label: 'Negative', ...evalResult.classificationReport.negative },
    { label: 'Positive', ...evalResult.classificationReport.positive },
    { label: 'Macro avg', ...evalResult.classificationReport.macroAvg },
    { label: 'Weighted avg', ...evalResult.classificationReport.weightedAvg },
  ];

  return (
    <div className="bg-white border border-[#E5EAF1] rounded-lg overflow-hidden">
      <div className="px-5 py-3.5 border-b border-[#E5EAF1]">
        <h3 className="text-sm font-semibold text-[#172033]">
          {evalResult.name} — Classification report
        </h3>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="bg-[#F8FAFC] border-b border-[#E5EAF1] text-[#64748B]">
            <tr>
              <th className="px-5 py-2.5 font-medium">Class</th>
              <th className="px-5 py-2.5 font-medium text-right">Precision</th>
              <th className="px-5 py-2.5 font-medium text-right">Recall</th>
              <th className="px-5 py-2.5 font-medium text-right">F1-score</th>
              <th className="px-5 py-2.5 font-medium text-right">Support</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E5EAF1] font-mono">
            {rows.map((row) => (
              <tr
                key={row.label}
                className={row.label.includes('avg') ? 'bg-[#F8FAFC]' : 'hover:bg-[#F8FAFC]'}
              >
                <td className="px-5 py-2.5 font-sans font-medium text-[#172033]">{row.label}</td>
                <td className="px-5 py-2.5 text-right tabular-nums text-[#172033]">
                  {(row.precision * 100).toFixed(1)}%
                </td>
                <td className="px-5 py-2.5 text-right tabular-nums text-[#172033]">
                  {(row.recall * 100).toFixed(1)}%
                </td>
                <td className="px-5 py-2.5 text-right tabular-nums font-medium text-[#3659C9]">
                  {(row.f1Score * 100).toFixed(1)}%
                </td>
                <td className="px-5 py-2.5 text-right tabular-nums text-[#64748B]">
                  {row.support}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function EvaluationPage({ evaluations, onNavigate }: EvaluationPageProps) {
  if (!evaluations) {
    return (
      <EmptyState
        icon={<BarChart3 className="h-5 w-5" />}
        title="No evaluation metrics yet"
        description="Train Logistic Regression and Multinomial Naive Bayes to compute actual Accuracy, Precision, Recall, F1-score, and confusion matrices on the held-out test split."
        actionLabel="Go to Model Training"
        onAction={() => onNavigate('training')}
      />
    );
  }

  const lr = evaluations.logistic_regression;
  const nb = evaluations.multinomial_nb;

  const comparisonData = [
    {
      metric: 'Accuracy',
      'Logistic Regression': Number((lr.accuracy * 100).toFixed(1)),
      'Multinomial Naive Bayes': Number((nb.accuracy * 100).toFixed(1)),
    },
    {
      metric: 'Precision',
      'Logistic Regression': Number((lr.precision * 100).toFixed(1)),
      'Multinomial Naive Bayes': Number((nb.precision * 100).toFixed(1)),
    },
    {
      metric: 'Recall',
      'Logistic Regression': Number((lr.recall * 100).toFixed(1)),
      'Multinomial Naive Bayes': Number((nb.recall * 100).toFixed(1)),
    },
    {
      metric: 'F1-score',
      'Logistic Regression': Number((lr.f1Score * 100).toFixed(1)),
      'Multinomial Naive Bayes': Number((nb.f1Score * 100).toFixed(1)),
    },
  ];

  const metricDefs = [
    {
      name: 'Accuracy',
      desc: 'Share of all test reviews classified correctly as Positive or Negative.',
      lrVal: lr.accuracy,
      nbVal: nb.accuracy,
    },
    {
      name: 'Precision',
      desc: 'Among reviews predicted Positive, the share that were actually Positive.',
      lrVal: lr.precision,
      nbVal: nb.precision,
    },
    {
      name: 'Recall',
      desc: 'Among all truly Positive reviews in the test set, the share correctly detected.',
      lrVal: lr.recall,
      nbVal: nb.recall,
    },
    {
      name: 'F1-score',
      desc: 'Harmonic mean of Precision and Recall — balances false positives and false negatives.',
      lrVal: lr.f1Score,
      nbVal: nb.f1Score,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-[#172033]">Model Evaluation</h2>
          <p className="mt-1 text-sm text-[#64748B]">
            Actual metrics evaluated on {lr.testSamples.toLocaleString()} held-out test reviews not seen during TF-IDF fitting or training.
          </p>
        </div>
      </div>

      {/* KPI comparison grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {metricDefs.map((m) => (
          <div key={m.name} className="bg-white border border-[#E5EAF1] rounded-lg p-5">
            <p className="text-xs font-medium text-[#64748B]">{m.name}</p>
            <div className="mt-2.5 space-y-1.5 font-mono tabular-nums">
              <div className="flex items-baseline justify-between">
                <span className="font-sans text-xs text-[#64748B]">LR</span>
                <span className="text-lg font-semibold text-[#3659C9]">
                  {(m.lrVal * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex items-baseline justify-between">
                <span className="font-sans text-xs text-[#64748B]">MNB</span>
                <span className="text-lg font-semibold text-[#16865B]">
                  {(m.nbVal * 100).toFixed(1)}%
                </span>
              </div>
            </div>
            <p className="mt-2.5 pt-2.5 border-t border-[#E5EAF1] text-[11.5px] leading-snug text-[#64748B]">
              {m.desc}
            </p>
          </div>
        ))}
      </div>

      {/* Side-by-side comparison chart */}
      <div className="bg-white border border-[#E5EAF1] rounded-lg p-6">
        <h3 className="text-sm font-semibold text-[#172033]">Model performance comparison (%)</h3>
        <p className="mt-0.5 text-xs text-[#64748B] mb-5">
          Direct comparison between Logistic Regression and Multinomial Naive Bayes on identical test samples.
        </p>
        <div className="h-[280px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparisonData} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E5EAF1" vertical={false} />
              <XAxis
                dataKey="metric"
                axisLine={{ stroke: '#E5EAF1' }}
                tickLine={false}
                tick={{ fill: '#172033', fontSize: 12, fontWeight: 500 }}
              />
              <YAxis
                domain={[0, 100]}
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#64748B', fontSize: 12 }}
                tickFormatter={(v) => `${v}%`}
              />
              <Tooltip
                cursor={{ fill: '#F8FAFC' }}
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  borderColor: '#E5EAF1',
                  borderRadius: '6px',
                  fontSize: '12px',
                }}
                formatter={(value: unknown) => [`${Number(value).toFixed(1)}%`]}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="Logistic Regression" fill="#3659C9" radius={[4, 4, 0, 0]} maxBarSize={42} />
              <Bar dataKey="Multinomial Naive Bayes" fill="#16865B" radius={[4, 4, 0, 0]} maxBarSize={42} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Confusion matrices */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ConfusionMatrixGrid evalResult={lr} />
        <ConfusionMatrixGrid evalResult={nb} />
      </div>

      {/* Classification reports */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ClassificationReportTable evalResult={lr} />
        <ClassificationReportTable evalResult={nb} />
      </div>
    </div>
  );
}
