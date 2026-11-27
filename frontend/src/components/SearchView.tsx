import { FormEvent, useCallback, useEffect, useState } from "react";
import {
  askQuestion,
  clearHistory,
  deleteHistoryEntry,
  listDocuments,
  listHistory,
  resolveImageUrl,
  searchDocuments,
} from "../api/client";
import type {
  AnswerResponse,
  AnswerStatus,
  DocumentRecord,
  HistoryEntry,
  SearchMode,
  SearchResponse,
  SearchResult,
} from "../api/types";
import type { PagePreviewTarget } from "./PageViewerModal";

interface SearchViewProps {
  isActive: boolean;
  onPreviewPage: (target: PagePreviewTarget) => void;
  onOpenDocument: (documentId: string, pageNumber?: number) => void;
}

function formatHistoryTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function SearchView({
  isActive,
  onPreviewPage,
  onOpenDocument,
}: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(5);
  const [mode, setMode] = useState<SearchMode>("visual");
  const [selectedDocId, setSelectedDocId] = useState<string>("");
  const [readyDocs, setReadyDocs] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [answerResult, setAnswerResult] = useState<AnswerResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);

  const loadHistory = useCallback(async () => {
    try {
      const res = await listHistory(30);
      setHistory(res.entries);
    } catch {
      // Keep UI usable even if history fetch fails transiently.
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!isActive) return;
    void listDocuments("ready")
      .then((res) => setReadyDocs(res.documents))
      .catch(() => {
        // Optional filter list; search still works if this fails.
      });
    void loadHistory();
  }, [isActive, loadHistory]);

  const runSearch = async (includeAnswer: boolean) => {
    const trimmed = query.trim();
    if (!trimmed) {
      setError("Enter a question or visual search query first.");
      return;
    }

    setLoading(true);
    setError(null);
    setActiveHistoryId(null);
    const payload = {
      query: trimmed,
      limit,
      document_ids: selectedDocId ? [selectedDocId] : [],
      mode,
    };

    try {
      if (includeAnswer) {
        const answerRes = await askQuestion(payload);
        setAnswerResult(answerRes);
        setSearchResult(null);
      } else {
        const searchRes = await searchDocuments(payload);
        setSearchResult(searchRes);
        setAnswerResult(null);
      }
      await loadHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search request failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleSelectHistory = (entry: HistoryEntry) => {
    setError(null);
    setActiveHistoryId(entry.id);
    setQuery(entry.query);
    setMode(entry.mode);
    setLimit(entry.limit);
    setSelectedDocId(entry.document_ids[0] ?? "");

    if (entry.kind === "answer") {
      setAnswerResult({
        query: entry.query,
        status: entry.status as AnswerStatus,
        answer: entry.answer,
        message: entry.message,
        citations: entry.citations,
        evidence: entry.evidence,
        is_mock_retrieval: entry.is_mock_retrieval,
        answer_provider: entry.provider_name ?? "unknown",
        answer_model: entry.model_name,
      });
      setSearchResult(null);
    } else {
      setSearchResult({
        query: entry.query,
        results: entry.evidence,
        retrieval_method: entry.retrieval_method,
        is_mock: entry.is_mock_retrieval,
        embedding_provider: entry.provider_name ?? "unknown",
        embedding_model: entry.model_name ?? "",
        score_note:
          "Ranking scores are model- and index-specific, not calibrated probabilities.",
      });
      setAnswerResult(null);
    }
  };

  const handleDeleteHistory = async (entryId: string) => {
    try {
      await deleteHistoryEntry(entryId);
      setHistory((prev) => prev.filter((item) => item.id !== entryId));
      if (activeHistoryId === entryId) {
        setActiveHistoryId(null);
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to delete history entry.",
      );
    }
  };

  const handleClearHistory = async () => {
    if (history.length === 0) return;
    if (!window.confirm("Clear all saved search and answer history?")) return;
    try {
      await clearHistory();
      setHistory([]);
      setActiveHistoryId(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to clear history.",
      );
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    void runSearch(true);
  };

  const evidence: SearchResult[] =
    answerResult?.evidence ?? searchResult?.results ?? [];
  const isMock =
    answerResult?.is_mock_retrieval ?? searchResult?.is_mock ?? false;
  const hasSearched = answerResult !== null || searchResult !== null;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-6 lg:col-span-8">
        <section
          aria-labelledby="search-heading"
          className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
        >
          <h2
            id="search-heading"
            className="text-base font-semibold text-slate-900"
          >
            Visual Page Search &amp; Grounded QA
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Search indexed PDF pages visually and inspect the original source
            page images.
          </p>

          <form onSubmit={handleSubmit} className="mt-4 space-y-4">
            <div>
              <label
                htmlFor="search-query"
                className="block text-xs font-medium uppercase tracking-wide text-slate-600"
              >
                Question or chart/table description
              </label>
              <input
                id="search-query"
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. Find the chart showing annual energy production by quarter"
                className="mt-1.5 block w-full rounded-md border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-900 focus:outline-none focus:ring-1 focus:ring-slate-900"
              />
            </div>

            <div className="flex flex-wrap items-end gap-4">
              <div>
                <label
                  htmlFor="retrieval-mode-select"
                  className="block text-xs font-medium uppercase tracking-wide text-slate-600"
                >
                  Retrieval mode
                </label>
                <select
                  id="retrieval-mode-select"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as SearchMode)}
                  className="mt-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                >
                  <option value="visual">Visual</option>
                  <option value="hybrid">Hybrid (Visual + Text)</option>
                  <option value="text">Text (BM25)</option>
                </select>
              </div>

              <div>
                <label
                  htmlFor="top-k-select"
                  className="block text-xs font-medium uppercase tracking-wide text-slate-600"
                >
                  Top-k pages
                </label>
                <select
                  id="top-k-select"
                  value={limit}
                  onChange={(e) => setLimit(Number(e.target.value))}
                  className="mt-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                >
                  {[3, 5, 8, 10, 15, 20].map((val) => (
                    <option key={val} value={val}>
                      {val} pages
                    </option>
                  ))}
                </select>
              </div>

              <div className="min-w-[180px] flex-1">
                <label
                  htmlFor="doc-filter-select"
                  className="block text-xs font-medium uppercase tracking-wide text-slate-600"
                >
                  Document filter
                </label>
                <select
                  id="doc-filter-select"
                  value={selectedDocId}
                  onChange={(e) => setSelectedDocId(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                >
                  <option value="">
                    All ready documents ({readyDocs.length})
                  </option>
                  {readyDocs.map((doc) => (
                    <option key={doc.id} value={doc.id}>
                      {doc.filename} ({doc.page_count}p)
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="submit"
                  disabled={loading}
                  className="rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-slate-800 disabled:opacity-50"
                >
                  {loading ? "Searching…" : "Search & Answer"}
                </button>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void runSearch(false)}
                  className="rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  Retrieve Pages Only
                </button>
              </div>
            </div>
          </form>

          {error && (
            <div
              role="alert"
              className="mt-4 rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
            >
              {error}
            </div>
          )}
        </section>

        {hasSearched && isMock && (
          <div
            role="status"
            className="rounded-md border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900"
          >
            <span className="font-semibold">Mock / Demo Retrieval Mode:</span>{" "}
            Results below were produced by the deterministic mock embedding
            provider (<code className="text-xs">visual_mock</code>) for pipeline
            testing and do not represent real semantic visual ranking.
          </div>
        )}

        {answerResult && (
          <section
            aria-labelledby="answer-heading"
            className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3
                id="answer-heading"
                className="text-base font-semibold text-slate-900"
              >
                Grounded Answer
              </h3>
              <span className="text-xs text-slate-500">
                Provider: {answerResult.answer_provider}
                {answerResult.answer_model
                  ? ` (${answerResult.answer_model})`
                  : ""}
              </span>
            </div>

            {answerResult.status === "answered" && answerResult.answer ? (
              <div className="mt-3 space-y-4">
                <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                  {answerResult.answer}
                </p>
                {answerResult.citations.length > 0 && (
                  <div>
                    <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
                      Citations
                    </p>
                    <div className="mt-2 flex flex-wrap gap-2">
                      {answerResult.citations.map((cit) => (
                        <button
                          key={`${cit.page_id}-${cit.page_number}`}
                          type="button"
                          onClick={() =>
                            onPreviewPage({
                              documentId: cit.document_id,
                              filename: cit.filename,
                              pageId: cit.page_id,
                              pageNumber: cit.page_number,
                              imageUrl: `/api/v1/pages/${cit.page_id}/image`,
                            })
                          }
                          className="rounded-full border border-slate-300 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-800 hover:bg-slate-100"
                        >
                          {cit.filename} · p.{cit.page_number}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : answerResult.status === "insufficient_evidence" ? (
              <div
                role="status"
                className="mt-3 rounded-md border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700"
              >
                <p className="font-medium text-slate-900">
                  Insufficient evidence
                </p>
                <p className="mt-1">
                  {answerResult.message ??
                    "The retrieved pages do not contain enough evidence to answer this question."}
                </p>
              </div>
            ) : (
              <div
                role="status"
                className="mt-3 rounded-md border border-sky-200 bg-sky-50 p-4 text-sm text-sky-900"
              >
                <p className="font-medium">
                  Vision answer provider not configured
                </p>
                <p className="mt-1">{answerResult.message}</p>
              </div>
            )}
          </section>
        )}

        {hasSearched && (
          <section
            aria-labelledby="evidence-heading"
            className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
          >
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3
                id="evidence-heading"
                className="text-base font-semibold text-slate-900"
              >
                Retrieved Page Evidence ({evidence.length})
              </h3>
              <p className="text-xs text-slate-500">
                Scores are model/index ranking scores, not calibrated
                probabilities.
              </p>
            </div>

            {evidence.length === 0 ? (
              <div className="mt-4 rounded-md border border-slate-200 bg-slate-50 p-6 text-center text-sm text-slate-600">
                No matching pages were found. Upload and wait for at least one
                PDF to reach <span className="font-medium">ready</span> status.
              </div>
            ) : (
              <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
                {evidence.map((item, index) => (
                  <article
                    key={item.page_id}
                    className="flex flex-col overflow-hidden rounded-lg border border-slate-200 bg-white transition hover:border-slate-400"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        onPreviewPage({
                          documentId: item.document_id,
                          filename: item.filename,
                          pageId: item.page_id,
                          pageNumber: item.page_number,
                          imageUrl: item.image_url,
                          score: item.score,
                        })
                      }
                      className="group relative block aspect-[4/3] w-full overflow-hidden bg-slate-100 text-left"
                    >
                      <img
                        src={resolveImageUrl(item.image_url)}
                        alt={`${item.filename}, page ${item.page_number}`}
                        loading="lazy"
                        className="h-full w-full object-contain p-2 transition group-hover:scale-[1.02]"
                      />
                      <span className="absolute left-2 top-2 rounded bg-slate-900/80 px-2 py-0.5 text-xs font-medium text-white">
                        #{index + 1} · p.{item.page_number}
                      </span>
                    </button>

                    <div className="flex flex-1 flex-col justify-between gap-2 border-t border-slate-100 p-3">
                      <div>
                        <p
                          className="truncate text-sm font-medium text-slate-900"
                          title={item.filename}
                        >
                          {item.filename}
                        </p>
                        <p className="mt-0.5 text-xs text-slate-600">
                          Page {item.page_number} · Score{" "}
                          {item.score.toFixed(4)} · {item.retrieval_method}
                        </p>
                      </div>
                      <div className="flex items-center gap-2 pt-1">
                        <button
                          type="button"
                          onClick={() =>
                            onPreviewPage({
                              documentId: item.document_id,
                              filename: item.filename,
                              pageId: item.page_id,
                              pageNumber: item.page_number,
                              imageUrl: item.image_url,
                              score: item.score,
                            })
                          }
                          className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                        >
                          Preview page
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            onOpenDocument(item.document_id, item.page_number)
                          }
                          className="rounded border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
                        >
                          Open doc
                        </button>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}
          </section>
        )}
      </div>

      <aside
        aria-labelledby="history-heading"
        className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm lg:col-span-4 lg:self-start"
      >
        <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h3
              id="history-heading"
              className="text-sm font-semibold text-slate-900"
            >
              Recent History ({history.length})
            </h3>
            <p className="text-xs text-slate-500">
              Saved in PostgreSQL — click to restore
            </p>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={() => void handleClearHistory()}
              className="rounded border border-slate-200 px-2 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 hover:text-rose-700"
            >
              Clear
            </button>
          )}
        </div>

        {historyLoading && history.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500" role="status">
            Loading history…
          </p>
        ) : history.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            Your searches and grounded answers will be saved here automatically.
          </p>
        ) : (
          <ul className="mt-3 max-h-[70vh] space-y-2 overflow-y-auto pr-1">
            {history.map((entry) => {
              const selected = activeHistoryId === entry.id;
              return (
                <li
                  key={entry.id}
                  className={`rounded-md border transition ${
                    selected
                      ? "border-slate-900 bg-slate-50"
                      : "border-slate-200 bg-white hover:border-slate-300"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2 p-3">
                    <button
                      type="button"
                      onClick={() => handleSelectHistory(entry)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <p className="line-clamp-2 text-sm font-medium text-slate-900">
                        {entry.query}
                      </p>
                      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-600">
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 font-medium capitalize text-slate-700">
                          {entry.kind}
                        </span>
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 capitalize text-slate-600">
                          {entry.mode}
                        </span>
                        <span>{entry.evidence.length}p</span>
                        <span>· {formatHistoryTime(entry.created_at)}</span>
                      </div>
                      {entry.answer && (
                        <p className="mt-1 line-clamp-2 text-xs text-slate-600">
                          {entry.answer}
                        </p>
                      )}
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete history item "${entry.query}"`}
                      onClick={() => void handleDeleteHistory(entry.id)}
                      className="rounded px-1.5 py-0.5 text-xs text-slate-400 hover:bg-rose-50 hover:text-rose-700"
                    >
                      ×
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </aside>
    </div>
  );
}
