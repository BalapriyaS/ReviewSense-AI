import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react';
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from '../services/api';
import type { DatasetSummary, LabeledRow, NavPage } from '../types/ml';

interface DatasetExplorerPageProps {
  dataset: DatasetSummary | null;
  onDatasetChanged: () => Promise<void>;
  onNavigate: (page: NavPage) => void;
  onNotify: (kind: 'success' | 'error', message: string) => void;
}

export function DatasetExplorerPage({
  dataset,
  onDatasetChanged,
  onNavigate,
  onNotify,
}: DatasetExplorerPageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [configuring, setConfiguring] = useState(false);

  const [textColumn, setTextColumn] = useState(dataset?.textColumn ?? '');
  const [labelColumn, setLabelColumn] = useState(dataset?.labelColumn ?? '');
  const [labelMode, setLabelMode] = useState<'sentiment' | 'rating'>(dataset?.labelMode ?? 'sentiment');
  const [ratingPositiveMin, setRatingPositiveMin] = useState(dataset?.ratingPositiveMin ?? 4);
  const [ratingNegativeMax, setRatingNegativeMax] = useState(dataset?.ratingNegativeMax ?? 2);
  const [neutralPolicy, setNeutralPolicy] = useState<'exclude' | 'positive' | 'negative'>(
    dataset?.neutralPolicy ?? 'exclude'
  );

  const [rows, setRows] = useState<LabeledRow[]>([]);
  const [totalRows, setTotalRows] = useState(0);
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [sentimentFilter, setSentimentFilter] = useState<'all' | 'positive' | 'negative'>('all');
  const [loadingRows, setLoadingRows] = useState(false);
  const pageSize = 15;

  useEffect(() => {
    if (dataset) {
      setTextColumn(dataset.textColumn);
      setLabelColumn(dataset.labelColumn);
      setLabelMode(dataset.labelMode);
      setRatingPositiveMin(dataset.ratingPositiveMin);
      setRatingNegativeMax(dataset.ratingNegativeMax);
      setNeutralPolicy(dataset.neutralPolicy);
    }
  }, [dataset]);

  const fetchRows = useCallback(async () => {
    if (!dataset) {
      setRows([]);
      setTotalRows(0);
      return;
    }
    setLoadingRows(true);
    try {
      const res = await api.getDatasetRows({
        search,
        sentiment: sentimentFilter,
        page,
        pageSize,
      });
      setRows(res.rows);
      setTotalRows(res.total);
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Could not load preview rows.');
    } finally {
      setLoadingRows(false);
    }
  }, [dataset, search, sentimentFilter, page, onNotify]);

  useEffect(() => {
    fetchRows();
  }, [fetchRows]);

  const processFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      onNotify('error', 'Only .csv dataset files are supported.');
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      onNotify('error', 'Please upload a CSV file smaller than 25 MB.');
      return;
    }

    setUploading(true);
    setProgress(20);
    try {
      const text = await file.text();
      setProgress(55);
      await api.uploadDataset(file.name, text);
      setProgress(85);
      setPage(1);
      setSearch('');
      setSentimentFilter('all');
      await onDatasetChanged();
      setProgress(100);
      onNotify('success', `Uploaded ${file.name} successfully.`);
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Failed to upload dataset.');
    } finally {
      setTimeout(() => {
        setUploading(false);
        setProgress(0);
      }, 300);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) void processFile(file);
  };

  const handleApplyConfig = async () => {
    if (!dataset) return;
    setConfiguring(true);
    try {
      await api.configureDataset({
        textColumn,
        labelColumn,
        labelMode,
        ratingPositiveMin,
        ratingNegativeMax,
        neutralPolicy,
      });
      setPage(1);
      await onDatasetChanged();
      onNotify('success', 'Column mapping and sentiment conversion updated.');
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Could not update column mapping.');
    } finally {
      setConfiguring(false);
    }
  };

  const handleClear = async () => {
    try {
      await api.clearDataset();
      setRows([]);
      setTotalRows(0);
      await onDatasetChanged();
      onNotify('success', 'Dataset removed from workspace.');
    } catch (err) {
      onNotify('error', err instanceof Error ? err.message : 'Failed to clear dataset.');
    }
  };

  const totalPages = Math.max(1, Math.ceil(totalRows / pageSize));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-[#172033]">Dataset Explorer</h2>
          <p className="mt-1 text-sm text-[#64748B]">
            Upload an Amazon product review CSV, audit data quality, and map text and label columns.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <a
            href="/api/sample-csv"
            download="sample_reviews_format.csv"
            className="inline-flex items-center gap-2 rounded-md border border-[#E5EAF1] bg-white px-3.5 py-2 text-xs font-medium text-[#172033] hover:bg-[#F8FAFC] whitespace-nowrap"
          >
            <Download className="h-3.5 w-3.5 text-[#64748B]" />
            <span>Download Sample Format</span>
          </a>
          {dataset && (
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#E5EAF1] bg-white px-3.5 py-2 text-xs font-medium text-[#B93842] hover:bg-[#FEF2F2] whitespace-nowrap cursor-pointer"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Remove Dataset</span>
            </button>
          )}
        </div>
      </div>

      {/* Upload dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`rounded-lg border border-dashed bg-white px-6 py-8 text-center transition-colors ${
          dragging ? 'border-[#3659C9] bg-[#EEF2FF]/50' : 'border-[#CBD5E1]'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,text/csv"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void processFile(file);
            e.target.value = '';
          }}
        />
        <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-lg bg-[#F1F5F9] text-[#3659C9]">
          {uploading ? <Loader2 className="h-5 w-5 animate-spin" /> : <Upload className="h-5 w-5" />}
        </div>
        <p className="mt-3 text-sm font-medium text-[#172033]">
          {uploading ? 'Processing CSV dataset…' : 'Drag and drop a CSV dataset here'}
        </p>
        <p className="mt-1 text-xs text-[#64748B]">
          Expected columns include review text (e.g. reviewText) plus sentiment or numeric rating (1–5).
        </p>
        <button
          type="button"
          disabled={uploading}
          onClick={() => fileInputRef.current?.click()}
          className="mt-4 inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
        >
          <span>Browse CSV File</span>
        </button>

        {uploading && (
          <div className="mx-auto mt-5 max-w-xs">
            <div className="h-1.5 w-full rounded-full bg-[#E5EAF1] overflow-hidden">
              <div
                className="h-full bg-[#3659C9] transition-all duration-200"
                style={{ width: `${progress}%` }}
              />
            </div>
            <p className="mt-1.5 text-[11px] font-mono text-[#64748B] tabular-nums">{progress}% uploaded</p>
          </div>
        )}
      </div>

      {!dataset ? (
        <div className="bg-white border border-[#E5EAF1] rounded-lg p-6">
          <h3 className="text-sm font-semibold text-[#172033]">Expected CSV structure</h3>
          <p className="mt-1 text-xs text-[#64748B]">
            Your CSV file can use any header names — you will map the exact columns after upload. Example format:
          </p>
          <div className="mt-4 overflow-x-auto border border-[#E5EAF1] rounded-md">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#F8FAFC] border-b border-[#E5EAF1] text-[#64748B]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">reviewText</th>
                  <th className="px-4 py-2.5 font-medium">rating</th>
                  <th className="px-4 py-2.5 font-medium">sentiment</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5EAF1] font-mono text-[11.5px] text-[#172033]">
                <tr>
                  <td className="px-4 py-2.5">&quot;Build quality is solid and battery lasts all week.&quot;</td>
                  <td className="px-4 py-2.5 tabular-nums">5</td>
                  <td className="px-4 py-2.5 text-[#16865B]">positive</td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5">&quot;Stopped working after three days and support never replied.&quot;</td>
                  <td className="px-4 py-2.5 tabular-nums">1</td>
                  <td className="px-4 py-2.5 text-[#B93842]">negative</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <>
          {/* Quality metrics strip */}
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Total rows</p>
              <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-[#172033]">
                {dataset.totalRows.toLocaleString()}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Columns</p>
              <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-[#172033]">
                {dataset.totalColumns}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Missing values</p>
              <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-[#172033]">
                {dataset.missingValuesTotal.toLocaleString()}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4">
              <p className="text-xs text-[#64748B]">Duplicate rows</p>
              <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-[#172033]">
                {dataset.duplicateRows.toLocaleString()}
              </p>
            </div>
            <div className="bg-white border border-[#E5EAF1] rounded-lg p-4 col-span-2 lg:col-span-1">
              <p className="text-xs text-[#64748B]">Valid labeled</p>
              <p className="mt-1 text-lg font-semibold font-mono tabular-nums text-[#3659C9]">
                {dataset.validLabeledRows.toLocaleString()}
              </p>
            </div>
          </div>

          {/* Column mapping & rating conversion */}
          <div className="bg-white border border-[#E5EAF1] rounded-lg p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#172033]">Column mapping & label conversion</h3>
                <p className="mt-0.5 text-xs text-[#64748B]">
                  Columns detected in <span className="font-mono text-[#172033]">{dataset.filename}</span>:{' '}
                  {dataset.columns.join(', ')}
                </p>
              </div>
              <button
                type="button"
                onClick={handleApplyConfig}
                disabled={configuring}
                className="inline-flex items-center gap-2 rounded-md border border-[#3659C9] bg-[#3659C9] px-4 py-1.5 text-xs font-medium text-white hover:bg-[#2B49AA] disabled:opacity-50 whitespace-nowrap cursor-pointer"
              >
                {configuring && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Apply Mapping</span>
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <label className="block">
                <span className="text-xs font-medium text-[#172033]">Review text column</span>
                <select
                  value={textColumn}
                  onChange={(e) => setTextColumn(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-[#E5EAF1] bg-white px-3 py-2 text-sm text-[#172033] focus:border-[#3659C9] focus:outline-none"
                >
                  {dataset.columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs font-medium text-[#172033]">Sentiment / rating column</span>
                <select
                  value={labelColumn}
                  onChange={(e) => setLabelColumn(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-[#E5EAF1] bg-white px-3 py-2 text-sm text-[#172033] focus:border-[#3659C9] focus:outline-none"
                >
                  {dataset.columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="text-xs font-medium text-[#172033]">Target type</span>
                <select
                  value={labelMode}
                  onChange={(e) => setLabelMode(e.target.value as 'sentiment' | 'rating')}
                  className="mt-1.5 w-full rounded-md border border-[#E5EAF1] bg-white px-3 py-2 text-sm text-[#172033] focus:border-[#3659C9] focus:outline-none"
                >
                  <option value="sentiment">Text label (positive / negative / 1 / 0)</option>
                  <option value="rating">Numeric rating (e.g. 1–5 stars)</option>
                </select>
              </label>
            </div>

            {labelMode === 'rating' && (
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-4 border-t border-[#E5EAF1]">
                <label className="block">
                  <span className="text-xs font-medium text-[#172033]">Positive rating threshold (&ge;)</span>
                  <input
                    type="number"
                    min={1}
                    max={5}
                    step={0.5}
                    value={ratingPositiveMin}
                    onChange={(e) => setRatingPositiveMin(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
                  />
                </label>
                <label className="block">
                  <span className="text-xs font-medium text-[#172033]">Negative rating threshold (&le;)</span>
                  <input
                    type="number"
                    min={1}
                    max={5}
                    step={0.5}
                    value={ratingNegativeMax}
                    onChange={(e) => setRatingNegativeMax(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-[#E5EAF1] px-3 py-2 text-sm font-mono tabular-nums focus:border-[#3659C9] focus:outline-none"
                  />
                </label>
                <label className="block">
                  <span className="text-xs font-medium text-[#172033]">Neutral ratings (e.g. 3)</span>
                  <select
                    value={neutralPolicy}
                    onChange={(e) => setNeutralPolicy(e.target.value as 'exclude' | 'positive' | 'negative')}
                    className="mt-1.5 w-full rounded-md border border-[#E5EAF1] bg-white px-3 py-2 text-sm text-[#172033] focus:border-[#3659C9] focus:outline-none"
                  >
                    <option value="exclude">Exclude from binary training</option>
                    <option value="positive">Treat as positive</option>
                    <option value="negative">Treat as negative</option>
                  </select>
                </label>
              </div>
            )}

            {/* Compact distribution summary bar */}
            <div className="pt-4 border-t border-[#E5EAF1]">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-2 tabular-nums">
                <span className="font-medium text-[#16865B]">
                  Positive: {dataset.positiveCount.toLocaleString()} ({dataset.positivePct}%)
                </span>
                <span className="text-[#64748B]">
                  Excluded/blank: {dataset.excludedRows.toLocaleString()}
                </span>
                <span className="font-medium text-[#B93842]">
                  Negative: {dataset.negativeCount.toLocaleString()} ({dataset.negativePct}%)
                </span>
              </div>
              <div className="flex h-2 w-full overflow-hidden rounded-full bg-[#E5EAF1]">
                <div className="bg-[#16865B]" style={{ width: `${dataset.positivePct}%` }} />
                <div className="bg-[#D94B55]" style={{ width: `${dataset.negativePct}%` }} />
              </div>
            </div>
          </div>

          {/* Searchable preview table */}
          <div className="bg-white border border-[#E5EAF1] rounded-lg overflow-hidden">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 px-5 py-4 border-b border-[#E5EAF1]">
              <div className="relative flex-1 max-w-sm">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#94A3B8]" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search review text…"
                  className="w-full rounded-md border border-[#E5EAF1] bg-[#F8FAFC] pl-9 pr-3 py-1.5 text-sm text-[#172033] placeholder:text-[#94A3B8] focus:border-[#3659C9] focus:bg-white focus:outline-none"
                />
              </div>

              <div className="flex items-center gap-1 rounded-md bg-[#F1F5F9] p-1 self-start sm:self-auto">
                {(['all', 'positive', 'negative'] as const).map((key) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => {
                      setSentimentFilter(key);
                      setPage(1);
                    }}
                    className={`rounded px-3 py-1 text-xs font-medium capitalize transition-colors cursor-pointer whitespace-nowrap ${
                      sentimentFilter === key
                        ? 'bg-white text-[#172033] shadow-xs'
                        : 'text-[#64748B] hover:text-[#172033]'
                    }`}
                  >
                    {key}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto clean-scroll">
              <table className="w-full text-left text-sm">
                <thead className="bg-[#F8FAFC] border-b border-[#E5EAF1] text-xs font-medium text-[#64748B]">
                  <tr>
                    <th className="px-5 py-2.5 w-16">#</th>
                    <th className="px-5 py-2.5">Review text</th>
                    <th className="px-5 py-2.5 w-24">Raw value</th>
                    <th className="px-5 py-2.5 w-28">Sentiment</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E5EAF1]">
                  {loadingRows ? (
                    <tr>
                      <td colSpan={4} className="px-5 py-10 text-center text-xs text-[#64748B]">
                        Loading rows…
                      </td>
                    </tr>
                  ) : rows.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="px-5 py-10 text-center text-xs text-[#64748B]">
                        No matching review rows found.
                      </td>
                    </tr>
                  ) : (
                    rows.map((row) => (
                      <tr key={row.rowIndex} className="hover:bg-[#F8FAFC]">
                        <td className="px-5 py-3 text-xs font-mono text-[#64748B] tabular-nums">
                          {row.rowIndex}
                        </td>
                        <td className="px-5 py-3 text-[13px] text-[#172033] max-w-xl">
                          <p className="line-clamp-2 leading-relaxed">{row.reviewText}</p>
                        </td>
                        <td className="px-5 py-3 text-xs font-mono text-[#64748B]">{row.rawLabel}</td>
                        <td
                          className={`px-5 py-3 text-xs font-semibold capitalize ${
                            row.sentiment === 'positive' ? 'text-[#16865B]' : 'text-[#B93842]'
                          }`}
                        >
                          {row.sentiment}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-t border-[#E5EAF1] bg-[#F8FAFC] text-xs text-[#64748B]">
              <span className="tabular-nums">
                Showing {rows.length} of {totalRows.toLocaleString()} matching rows
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="inline-flex items-center gap-1 rounded border border-[#E5EAF1] bg-white px-2.5 py-1 text-xs text-[#172033] disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  Prev
                </button>
                <span className="font-mono tabular-nums">
                  {page} / {totalPages}
                </span>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="inline-flex items-center gap-1 rounded border border-[#E5EAF1] bg-white px-2.5 py-1 text-xs text-[#172033] disabled:opacity-40 cursor-pointer"
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => onNavigate('preprocessing')}
              className="inline-flex items-center gap-2 rounded-md bg-[#3659C9] px-4 py-2 text-sm font-medium text-white hover:bg-[#2B49AA] whitespace-nowrap cursor-pointer"
            >
              <span>Proceed to Text Preprocessing</span>
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </>
      )}
    </div>
  );
}
