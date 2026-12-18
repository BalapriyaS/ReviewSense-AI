import { useState } from 'react';
import { ArrowRight, Loader2, Play, SlidersHorizontal } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';
import type { NavPage, PreprocessingStats, TfidfMetadata } from '../types/ml';

interface TfidfPageProps {
  preprocessing: PreprocessingStats | null;
  tfidf: TfidfMetadata | null;
  onUpdated: () => Promise<void>;
  onNavigate: (page: NavPage) => void;
  onNotify: (kind: 'success' | 'error', message: string) => void;
}

export function TfidfPage({
  preprocessing,
  tfidf,
  onUpdated,
  onNavigate,
  onNotify,
}: TfidfPageProps) {
  const [maxFeatures, setMaxFeatures] = useState(tfidf?.maxFeatures ?? 2500);
  const [ngramMax, setNgramMax] = useState(tfidf?.ngramRange === '(1, 1)' ? 1 : 2);
  const [testSize, setTestSize] = useState(tfidf?.testSize ?? 0.2);
  const [randomState, setRandomState] = useState(tfidf?.randomState ?? 42);
  const [running, setRunning] = useState(false);

  if (!preprocessing) {
    return (
      <EmptyState
        icon={<SlidersHorizontal className="h-5 w-5" />}
        title="Preprocessing required before TF-IDF"
        description="Run text preprocessing first so clean review tokens are ready for splitting and TF-IDF vectorization."
        actionLabel="Go to Text Preprocessing"
        onAction={() => onNavigate('preprocessing')}
      />
    );
  }

  const handleExtract = async () => {
    setRunning(true);
    try {
      const meta = await api.runTfidf({
        maxFeatures,
        ngramMax,
        testSize,
        randomState,
      });
      await onUpdated();
      onNotify(
        'success',
        `Extracted ${meta.vocabularySize.toLocaleString()} TF-IDF features (${meta.trainSamples} train / ${meta.testSamples} test).`
      );
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'TF-IDF feature extraction failed.');
    } finally {
      setRunning(false);
    }
  };

  const chartData = tfidf ? tfidf.sampleFeatures.slice(0, 12) : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-[#172033]">Feature Extraction (TF-IDF)</h2>
          <p className="mt-1 text-sm text-[#64748B]">
            Split the dataset first, then fit TF-IDF exclusively on training text to prevent data leakage.
          </p>
        </div>

        <button
          type="button"
          onClick={handleExtract}
          disabled={running}
          className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
        >
          {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
          <span>{tfidf ? 'Recompute TF-IDF' : 'Extract TF-IDF Features'}</span>
        </button>
      </div>

      {/* Configuration */}
      <div className="bg-white border border-[#E5EAF1] rounded-lg p-6">
        <h3 className="text-sm font-semibold text-[#172033] mb-4">Vectorizer & split configuration</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <label className="block">
            <span className="text-xs font-medium text-[#172033]">Max features</span>
            <input
              type="number"
              min={100}
              max={20000}
              step={100}
              value={maxFeatures}
              onChange={(e) => setMaxFeatures(Number(e.target.value))}
              className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
            />
          </label>

          <label className="block">
            <span className="text-xs font-medium text-[#172033]">N-gram range</span>
            <select
              value={ngramMax}
              onChange={(e) => setNgramMax(Number(e.target.value))}
              className="mt-1.5 w-full rounded-md border border-[#E5EAF1] bg-white px-3 py-2 text-sm text-[#172033] focus:border-[#3659C9] focus:outline-none"
            >
              <option value={1}>Unigrams only (1, 1)</option>
              <option value={2}>Unigrams + bigrams (1, 2)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-xs font-medium text-[#172033]">Test split ratio</span>
            <select
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="mt-1.5 w-full rounded-md border border-[#E5EAF1] bg-white px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
            >
              <option value={0.2}>0.20 (80:20 split)</option>
              <option value={0.25}>0.25 (75:25 split)</option>
              <option value={0.3}>0.30 (70:30 split)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-xs font-medium text-[#172033]">Random state</span>
            <input
              type="number"
              value={randomState}
              onChange={(e) => setRandomState(Number(e.target.value))}
              className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
            />
          </label>
        </div>

        <p className="mt-4 pt-4 border-t border-[#E5EAF1] text-xs leading-relaxed text-[#64748B]">
          <strong className="text-[#172033]">How TF-IDF works:</strong> Term Frequency–Inverse Document Frequency
          converts words into numerical weights. Words that appear often inside one review but rarely across other
          reviews receive higher scores, helping classifiers focus on sentiment-bearing terms rather than generic vocabulary.
        </p>
      </div>

      {tfidf && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Vocabulary size</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
                {tfidf.vocabularySize.toLocaleString()}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Train matrix shape</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#3659C9]">
                {tfidf.trainMatrixShape[0]} &times; {tfidf.trainMatrixShape[1]}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Test matrix shape</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
                {tfidf.testMatrixShape[0]} &times; {tfidf.testMatrixShape[1]}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Matrix sparsity</p>
              <p className="mt-1 text-xl font-semibold font-mono tabular-nums text-[#172033]">
                {tfidf.sparsityPct}%
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Top terms chart */}
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-5">
              <h3 className="text-sm font-semibold text-[#172033]">Top weighted terms (training set)</h3>
              <p className="mt-0.5 text-xs text-[#64748B] mb-4">
                Mean TF-IDF score across {tfidf.trainSamples.toLocaleString()} training reviews.
              </p>
              <div className="h-[300px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    layout="vertical"
                    margin={{ top: 0, right: 20, left: 10, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E5EAF1" horizontal={false} />
                    <XAxis
                      type="number"
                      axisLine={{ stroke: '#E5EAF1' }}
                      tickLine={false}
                      tick={{ fill: '#64748B', fontSize: 11 }}
                    />
                    <YAxis
                      type="category"
                      dataKey="term"
                      width={96}
                      axisLine={false}
                      tickLine={false}
                      tick={{ fill: '#172033', fontSize: 11.5 }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#FFFFFF',
                        borderColor: '#E5EAF1',
                        borderRadius: '6px',
                        fontSize: '12px',
                      }}
                      formatter={(value: unknown) => [Number(value).toFixed(4), 'Mean TF-IDF']}
                    />
                    <Bar dataKey="meanWeight" fill="#3659C9" radius={[0, 3, 3, 0]} maxBarSize={18} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Sample numerical feature values */}
            <div className="bg-white border border-[#E5EAF1] rounded-lg overflow-hidden">
              <div className="px-5 py-4 border-b border-[#E5EAF1]">
                <h3 className="text-sm font-semibold text-[#172033]">Sample feature weights</h3>
                <p className="mt-0.5 text-xs text-[#64748B]">
                  Inverse Document Frequency (IDF) and mean training weight.
                </p>
              </div>
              <div className="overflow-x-auto max-h-[320px] clean-scroll">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-[#F8FAFC] border-b border-[#E5EAF1] text-[#64748B]">
                    <tr>
                      <th className="px-5 py-2.5 font-medium">Term</th>
                      <th className="px-5 py-2.5 font-medium text-right">IDF</th>
                      <th className="px-5 py-2.5 font-medium text-right">Mean TF-IDF</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E5EAF1] font-mono">
                    {tfidf.sampleFeatures.map((feat) => (
                      <tr key={feat.term} className="hover:bg-[#F8FAFC]">
                        <td className="px-5 py-2 text-[#172033]">{feat.term}</td>
                        <td className="px-5 py-2 text-right text-[#64748B] tabular-nums">
                          {feat.idf.toFixed(4)}
                        </td>
                        <td className="px-5 py-2 text-right font-medium text-[#3659C9] tabular-nums">
                          {feat.meanWeight.toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Sample sparse document vectors */}
          <div className="bg-white border border-[#E5EAF1] rounded-lg overflow-hidden">
            <div className="px-5 py-4 border-b border-[#E5EAF1]">
              <h3 className="text-sm font-semibold text-[#172033]">Sample sparse vector representations</h3>
              <p className="mt-0.5 text-xs text-[#64748B]">
                Highest-weighted TF-IDF features inside individual training reviews (L2-normalized).
              </p>
            </div>
            <div className="divide-y divide-[#E5EAF1]">
              {tfidf.sampleMatrixRows.map((sample) => (
                <div key={sample.row} className="px-5 py-3 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-4 text-xs">
                  <div className="w-36 shrink-0 flex items-center gap-2 tabular-nums">
                    <span className="font-mono text-[#64748B]">Row {sample.row}</span>
                    <span aria-hidden="true" className="text-[#CBD5E1]">·</span>
                    <span
                      className={`font-medium capitalize ${
                        sample.sentiment === 'positive' ? 'text-[#16865B]' : 'text-[#B93842]'
                      }`}
                    >
                      {sample.sentiment}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11.5px] text-[#172033]">
                    {sample.terms.length === 0 ? (
                      <span className="text-[#94A3B8]">All zero vector</span>
                    ) : (
                      sample.terms.map((t) => (
                        <span key={t.term} className="tabular-nums">
                          {t.term}: <span className="text-[#3659C9]">{t.weight.toFixed(3)}</span>
                        </span>
                      ))
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => onNavigate('training')}
              className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] whitespace-nowrap cursor-pointer"
            >
              <span>Proceed to Model Training</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </>
      )}
    </div>
  );
}
