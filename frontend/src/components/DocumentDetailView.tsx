import { useCallback, useEffect, useState } from "react";
import {
  deleteDocument,
  getDocumentDetail,
  resolveImageUrl,
  retryDocument,
} from "../api/client";
import type { DocumentDetailResponse } from "../api/types";
import { StatusBadge } from "./StatusBadge";

interface DocumentDetailViewProps {
  documentId: string;
  initialPageNumber?: number;
  onBack: () => void;
}

export function DocumentDetailView({
  documentId,
  initialPageNumber,
  onBack,
}: DocumentDetailViewProps) {
  const [detail, setDetail] = useState<DocumentDetailResponse | null>(null);
  const [selectedPageNumber, setSelectedPageNumber] = useState<number>(
    initialPageNumber ?? 1,
  );
  const [zoomed, setZoomed] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const loadDetail = useCallback(
    async (silent = false) => {
      if (!silent) setLoading(true);
      setError(null);
      try {
        const res = await getDocumentDetail(documentId);
        setDetail(res);
        setSelectedPageNumber((prev) => {
          if (res.pages.some((p) => p.page_number === prev)) {
            return prev;
          }
          return res.pages[0]?.page_number ?? 1;
        });
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to load document detail.",
        );
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [documentId],
  );

  useEffect(() => {
    setSelectedPageNumber(initialPageNumber ?? 1);
  }, [documentId, initialPageNumber]);

  useEffect(() => {
    void loadDetail();
  }, [loadDetail]);

  const isActive =
    detail?.document.status === "queued" ||
    detail?.document.status === "processing";

  useEffect(() => {
    if (!isActive) return;
    const timer = window.setInterval(() => {
      void loadDetail(true);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [isActive, loadDetail]);

  const handleRetry = async () => {
    setBusy(true);
    setError(null);
    try {
      await retryDocument(documentId);
      await loadDetail(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to retry job.");
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async () => {
    if (!detail) return;
    const confirmed = window.confirm(
      `Delete "${detail.document.filename}" and all rendered pages and vectors?`,
    );
    if (!confirmed) return;
    setBusy(true);
    try {
      await deleteDocument(documentId);
      onBack();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
      setBusy(false);
    }
  };

  if (loading && !detail) {
    return (
      <p className="text-sm text-slate-600" role="status">
        Loading document…
      </p>
    );
  }

  if (error && !detail) {
    return (
      <div className="space-y-4">
        <button
          type="button"
          onClick={onBack}
          className="text-sm font-medium text-slate-700 hover:text-slate-900"
        >
          ← Back to Documents
        </button>
        <div
          role="alert"
          className="rounded-md border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          {error}
        </div>
      </div>
    );
  }

  if (!detail) return null;

  const { document: doc, latest_job: job, pages } = detail;
  const activePage =
    pages.find((p) => p.page_number === selectedPageNumber) ?? pages[0] ?? null;

  const progressPercent =
    job && job.progress_total > 0
      ? Math.min(
          100,
          Math.round((job.progress_current / job.progress_total) * 100),
        )
      : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={onBack}
          className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          ← Back to Documents
        </button>
        <div className="flex items-center gap-2">
          {doc.status === "failed" && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRetry()}
              className="rounded-md border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-900 hover:bg-amber-100 disabled:opacity-50"
            >
              Retry ingestion
            </button>
          )}
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleDelete()}
            className="rounded-md border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50"
          >
            Delete document
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
        >
          {error}
        </div>
      )}

      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <h2 className="truncate text-lg font-semibold text-slate-900">
              {doc.filename}
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              {doc.page_count} page{doc.page_count === 1 ? "" : "s"} ·{" "}
              {(doc.file_size_bytes / 1024).toFixed(1)} KB · SHA-256{" "}
              <code>{doc.content_sha256.slice(0, 12)}…</code>
            </p>
          </div>
          <StatusBadge status={doc.status} />
        </div>

        {job && (
          <div className="mt-4 space-y-2 border-t border-slate-100 pt-4">
            <div className="flex items-center justify-between text-xs text-slate-600">
              <span>
                Ingestion progress: {job.progress_current} / {job.progress_total}{" "}
                pages
              </span>
              <span>{progressPercent}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className={`h-full transition-all ${
                  job.status === "failed"
                    ? "bg-rose-500"
                    : job.status === "ready"
                      ? "bg-emerald-500"
                      : "bg-sky-500"
                }`}
                style={{ width: `${progressPercent}%` }}
              />
            </div>
          </div>
        )}

        {doc.error_message && (
          <div
            role="alert"
            className="mt-4 rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
          >
            <span className="font-medium">Ingestion error: </span>
            {doc.error_message}
          </div>
        )}
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <aside
          aria-label="Document pages"
          className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm lg:col-span-3"
        >
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Pages ({pages.length})
          </h3>
          {pages.length === 0 ? (
            <p className="mt-3 text-sm text-slate-600">
              {isActive
                ? "Rendering pages…"
                : "No rendered pages available yet."}
            </p>
          ) : (
            <ul className="mt-3 max-h-[65vh] space-y-2 overflow-y-auto pr-1">
              {pages.map((page) => {
                const isSelected = activePage?.id === page.id;
                return (
                  <li key={page.id}>
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedPageNumber(page.page_number);
                        setZoomed(false);
                      }}
                      className={`flex w-full items-center justify-between rounded-md border px-3 py-2 text-left text-sm transition ${
                        isSelected
                          ? "border-slate-900 bg-slate-900 text-white"
                          : "border-slate-200 bg-white text-slate-800 hover:bg-slate-50"
                      }`}
                    >
                      <span className="font-medium">Page {page.page_number}</span>
                      <span
                        className={`text-xs ${
                          isSelected ? "text-slate-200" : "text-slate-500"
                        }`}
                      >
                        {page.visual_index_status}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </aside>

        <div className="rounded-lg border border-slate-200 bg-white shadow-sm lg:col-span-9">
          {activePage ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
                <div className="text-sm font-medium text-slate-900">
                  Page {activePage.page_number} of {pages.length}
                  <span className="ml-2 text-xs font-normal text-slate-500">
                    ({activePage.width} × {activePage.height}px)
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={activePage.page_number <= 1}
                    onClick={() =>
                      setSelectedPageNumber((n) => Math.max(1, n - 1))
                    }
                    className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                  >
                    Prev
                  </button>
                  <button
                    type="button"
                    disabled={activePage.page_number >= pages.length}
                    onClick={() =>
                      setSelectedPageNumber((n) => Math.min(pages.length, n + 1))
                    }
                    className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                  >
                    Next
                  </button>
                  <button
                    type="button"
                    onClick={() => setZoomed((z) => !z)}
                    className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    {zoomed ? "Fit" : "Zoom 150%"}
                  </button>
                  <a
                    href={resolveImageUrl(activePage.image_url)}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Original PNG
                  </a>
                </div>
              </div>
              <div className="max-h-[75vh] overflow-auto bg-slate-100 p-4">
                <div className="flex justify-center">
                  <img
                    src={resolveImageUrl(activePage.image_url)}
                    alt={`${doc.filename}, page ${activePage.page_number}`}
                    className={
                      zoomed
                        ? "w-[150%] max-w-none rounded border border-slate-200 bg-white shadow"
                        : "max-h-[68vh] w-auto rounded border border-slate-200 bg-white shadow"
                    }
                  />
                </div>
              </div>
            </>
          ) : (
            <div className="p-10 text-center text-sm text-slate-600">
              Select a rendered page to inspect its image.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
