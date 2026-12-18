import { useState } from 'react';
import { ArrowRight, Check, Database, Loader2, Play } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';
import type {
  DatasetSummary,
  NavPage,
  PreprocessingComparison,
  PreprocessingStats,
} from '../types/ml';

interface PreprocessingPageProps {
  dataset: DatasetSummary | null;
  stats: PreprocessingStats | null;
  comparisons: PreprocessingComparison[];
  onUpdated: () => Promise<void>;
  onNavigate: (page: NavPage) => void;
  onNotify: (kind: 'success' | 'error', message: string) => void;
}

export function PreprocessingPage({
  dataset,
  stats,
  comparisons,
  onUpdated,
  onNavigate,
  onNotify,
}: PreprocessingPageProps) {
  const [removeStopwords, setRemoveStopwords] = useState(stats?.removeStopwords ?? true);
  const [preserveNegations, setPreserveNegations] = useState(stats?.preserveNegations ?? true);
  const [running, setRunning] = useState(false);

  if (!dataset) {
    return (
      <EmptyState
        icon={<Database className="h-5 w-5" />}
        title="No dataset available for preprocessing"
        description="Upload a product review CSV in Dataset Explorer before running the NLP text cleaning pipeline."
        actionLabel="Go to Dataset Explorer"
        onAction={() => onNavigate('dataset')}
      />
    );
  }

  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await api.runPreprocess({ removeStopwords, preserveNegations });
      await onUpdated();
      onNotify(
        'success',
        `Cleaned ${res.stats.totalProcessed.toLocaleString()} reviews (${res.stats.reductionPct}% token reduction).`
      );
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Text preprocessing failed.');
    } finally {
      setRunning(false);
    }
  };

  const pipelineSteps = [
    'Missing value handling',
    'HTML tag & entity removal',
    'Lowercase conversion',
    'URL & special character removal',
    'Extra whitespace normalization',
    'Tokenization',
    removeStopwords
      ? preserveNegations
        ? 'Stopword removal (negations preserved)'
        : 'Stopword removal (full NLTK list)'
      : 'Stopword removal (skipped)',
    'Cleaned text assembly for TF-IDF',
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-[#172033]">Text Preprocessing</h2>
          <p className="mt-1 text-sm text-[#64748B]">
            Clean raw Amazon review text using regular expressions, tokenization, and stopword filtering.
          </p>
        </div>

        <button
          type="button"
          onClick={handleRun}
          disabled={running}
          className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
        >
          {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
          <span>{stats ? 'Re-run Preprocessing' : 'Run Preprocessing'}</span>
        </button>
      </div>

      {/* Controls & step list */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white border border-[#E5EAF1] rounded-lg p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#172033]">Pipeline options</h3>

          <label className="flex items-start gap-3 cursor-pointer">
            <input
              type="checkbox"
              checked={removeStopwords}
              onChange={(e) => setRemoveStopwords(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-[#CBD5E1] accent-[#3659C9]"
            />
            <div>
              <span className="text-sm font-medium text-[#172033]">Remove English stopwords</span>
              <p className="text-xs text-[#64748B] mt-0.5">
                Drops high-frequency filler words such as &ldquo;the&rdquo;, &ldquo;is&rdquo;, and &ldquo;and&rdquo;.
              </p>
            </div>
          </label>

          <label className={`flex items-start gap-3 ${removeStopwords ? 'cursor-pointer' : 'opacity-50'}`}>
            <input
              type="checkbox"
              disabled={!removeStopwords}
              checked={preserveNegations}
              onChange={(e) => setPreserveNegations(e.target.checked)}
              className="mt-0.5 h-4 w-4 rounded border-[#CBD5E1] accent-[#3659C9]"
            />
            <div>
              <span className="text-sm font-medium text-[#172033]">Preserve negation words</span>
              <p className="text-xs text-[#64748B] mt-0.5">
                Keeps words like &ldquo;not&rdquo;, &ldquo;never&rdquo;, and &ldquo;no&rdquo; so negative phrases retain meaning.
              </p>
            </div>
          </label>

          <p className="pt-3 border-t border-[#E5EAF1] text-xs text-[#64748B] tabular-nums">
            Ready to clean <strong className="text-[#172033]">{dataset.validLabeledRows.toLocaleString()}</strong> valid reviews from{' '}
            <span className="font-mono">{dataset.filename}</span>.
          </p>
        </div>

        <div className="lg:col-span-2 bg-white border border-[#E5EAF1] rounded-lg p-5">
          <div className="flex items-center justify-between gap-2 mb-4">
            <h3 className="text-sm font-semibold text-[#172033]">Preprocessing steps</h3>
            <span className="text-xs text-[#64748B]">
              {stats ? 'Completed on uploaded dataset' : 'Ready to execute'}
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {pipelineSteps.map((step, i) => (
              <div
                key={step}
                className="flex items-center gap-2.5 rounded-md border border-[#E5EAF1] bg-[#F8FAFC] px-3 py-2 text-xs text-[#172033]"
              >
                <span
                  className={`flex h-5 w-5 shrink-0 items-center justify-center rounded text-[10px] font-mono ${
                    stats ? 'bg-[#16865B]/15 text-[#16865B]' : 'bg-[#E5EAF1] text-[#64748B]'
                  }`}
                >
                  {stats ? <Check className="h-3 w-3" /> : i + 1}
                </span>
                <span>{step}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Results summary & before/after comparison */}
      {stats && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Reviews processed</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
                {stats.totalProcessed.toLocaleString()}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Avg words before</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
                {stats.avgWordsBefore}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Avg words after</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#3659C9]">
                {stats.avgWordsAfter}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Noise reduction</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#16865B]">
                {stats.reductionPct}%
              </p>
            </div>
          </div>

          <div className="bg-white border border-[#E5EAF1] rounded-lg overflow-hidden">
            <div className="px-5 py-4 border-b border-[#E5EAF1]">
              <h3 className="text-sm font-semibold text-[#172033]">Before and after comparison</h3>
              <p className="mt-0.5 text-xs text-[#64748B]">
                Actual cleaned outputs generated by the server NLP pipeline (first {comparisons.length} rows).
              </p>
            </div>
            <div className="overflow-x-auto clean-scroll">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#F8FAFC] border-b border-[#E5EAF1] text-[#64748B] font-medium">
                  <tr>
                    <th className="px-5 py-2.5 w-14">Row</th>
                    <th className="px-5 py-2.5">Original review</th>
                    <th className="px-5 py-2.5">Cleaned review</th>
                    <th className="px-5 py-2.5 w-24 text-right">Words before</th>
                    <th className="px-5 py-2.5 w-24 text-right">Words after</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E5EAF1]">
                  {comparisons.map((row) => (
                    <tr key={row.index} className="hover:bg-[#F8FAFC] align-top">
                      <td className="px-5 py-3 font-mono text-[#64748B] tabular-nums">{row.index + 1}</td>
                      <td className="px-5 py-3 text-[#172033] max-w-md leading-relaxed">
                        {row.original || <span className="text-[#94A3B8]">(empty)</span>}
                      </td>
                      <td className="px-5 py-3 font-mono text-[11.5px] text-[#3659C9] max-w-md leading-relaxed">
                        {row.cleaned || <span className="text-[#94A3B8]">(no tokens retained)</span>}
                      </td>
                      <td className="px-5 py-3 text-right font-mono text-[#64748B] tabular-nums">
                        {row.wordsBefore}
                      </td>
                      <td className="px-5 py-3 text-right font-mono font-medium text-[#172033] tabular-nums">
                        {row.wordsAfter}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => onNavigate('tfidf')}
              className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] whitespace-nowrap cursor-pointer"
            >
              <span>Proceed to Feature Extraction</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </>
      )}
    </div>
  );
}
