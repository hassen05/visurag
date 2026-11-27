import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteDocument,
  listDocuments,
  retryDocument,
  uploadDocument,
} from "../api/client";
import type { DocumentRecord } from "../api/types";
import { StatusBadge } from "./StatusBadge";

interface DocumentsViewProps {
  onSelectDocument: (documentId: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString();
}

export function DocumentsView({ onSelectDocument }: DocumentsViewProps) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [busyDocId, setBusyDocId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDocuments = useCallback(async (silent = false) => {
    if (!silent) {
      setLoading(true);
    }
    setError(null);
    try {
      const response = await listDocuments();
      setDocuments(response.documents);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load documents.",
      );
    } finally {
      if (!silent) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  // Poll automatically while any document is queued or processing
  const hasActiveIngestion = documents.some(
    (doc) => doc.status === "queued" || doc.status === "processing",
  );
  useEffect(() => {
    if (!hasActiveIngestion) return;
    const timer = window.setInterval(() => {
      void loadDocuments(true);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasActiveIngestion, loadDocuments]);

  const handleFilesSelected = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setUploadError(null);
    setUploadNotice(null);

    const messages: string[] = [];
    try {
      for (const file of Array.from(files)) {
        const res = await uploadDocument(file);
        if (res.deduplicated) {
          messages.push(
            `${res.document.filename} already exists (status: ${res.document.status}).`,
          );
        } else {
          messages.push(
            `Queued ${res.document.filename} (${res.document.page_count} page${res.document.page_count === 1 ? "" : "s"}).`,
          );
        }
      }
      setUploadNotice(messages.join(" "));
      await loadDocuments(true);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "PDF upload failed.",
      );
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleRetry = async (documentId: string) => {
    setBusyDocId(documentId);
    setError(null);
    try {
      await retryDocument(documentId);
      await loadDocuments(true);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to retry ingestion.",
      );
    } finally {
      setBusyDocId(null);
    }
  };

  const handleDelete = async (doc: DocumentRecord) => {
    const confirmed = window.confirm(
      `Delete "${doc.filename}" and all rendered page images and indexed vectors?`,
    );
    if (!confirmed) return;

    setBusyDocId(doc.id);
    setError(null);
    try {
      await deleteDocument(doc.id);
      setDocuments((prev) => prev.filter((item) => item.id !== doc.id));
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to delete document.",
      );
    } finally {
      setBusyDocId(null);
    }
  };

  return (
    <div className="space-y-6">
      <section
        aria-labelledby="upload-heading"
        className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2
              id="upload-heading"
              className="text-base font-semibold text-slate-900"
            >
              Upload PDF Documents
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              PDF files only. Pages are rendered and visually indexed
              asynchronously by the background worker.
            </p>
          </div>
          <div>
            <input
              ref={fileInputRef}
              id="pdf-upload-input"
              type="file"
              accept="application/pdf,.pdf"
              multiple
              disabled={uploading}
              onChange={(e) => void handleFilesSelected(e.target.files)}
              className="sr-only"
            />
            <label
              htmlFor="pdf-upload-input"
              className={`inline-flex cursor-pointer items-center rounded-md bg-slate-900 px-4 py-2 text-sm font-medium text-white shadow-sm hover:bg-slate-800 ${
                uploading ? "pointer-events-none opacity-60" : ""
              }`}
            >
              {uploading ? "Uploading…" : "Choose PDF file(s)"}
            </label>
          </div>
        </div>

        {uploadNotice && (
          <div
            role="status"
            className="mt-4 rounded-md border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800"
          >
            {uploadNotice}
          </div>
        )}

        {uploadError && (
          <div
            role="alert"
            className="mt-4 rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
          >
            {uploadError}
          </div>
        )}
      </section>

      <section
        aria-labelledby="documents-list-heading"
        className="rounded-lg border border-slate-200 bg-white shadow-sm"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-6 py-4">
          <div>
            <h2
              id="documents-list-heading"
              className="text-base font-semibold text-slate-900"
            >
              Documents ({documents.length})
            </h2>
            {hasActiveIngestion && (
              <p className="text-xs text-sky-700">
                Auto-refreshing while ingestion is in progress…
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={() => void loadDocuments()}
            disabled={loading}
            className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            Refresh
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="m-6 rounded-md border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
          >
            {error}
          </div>
        )}

        {loading && documents.length === 0 ? (
          <p className="p-6 text-sm text-slate-600" role="status">
            Loading documents…
          </p>
        ) : documents.length === 0 ? (
          <div className="p-8 text-center">
            <p className="text-sm font-medium text-slate-900">
              No PDFs uploaded yet
            </p>
            <p className="mt-1 text-sm text-slate-600">
              Upload one or more PDF documents above to render pages and index
              them for visual search.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th scope="col" className="px-6 py-3 font-medium">
                    Filename
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Pages
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Size
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Status
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Created
                  </th>
                  <th scope="col" className="px-6 py-3 text-right font-medium">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 bg-white">
                {documents.map((doc) => {
                  const isBusy = busyDocId === doc.id;
                  return (
                    <tr key={doc.id} className="hover:bg-slate-50/70">
                      <td className="px-6 py-3.5">
                        <button
                          type="button"
                          onClick={() => onSelectDocument(doc.id)}
                          className="text-left font-medium text-slate-900 underline-offset-2 hover:text-sky-700 hover:underline"
                        >
                          {doc.filename}
                        </button>
                        {doc.error_message && (
                          <p className="mt-1 text-xs text-rose-700">
                            {doc.error_message}
                          </p>
                        )}
                      </td>
                      <td className="px-4 py-3.5 text-slate-700">
                        {doc.page_count}
                      </td>
                      <td className="px-4 py-3.5 text-slate-600">
                        {formatBytes(doc.file_size_bytes)}
                      </td>
                      <td className="px-4 py-3.5">
                        <StatusBadge status={doc.status} />
                      </td>
                      <td className="px-4 py-3.5 text-xs text-slate-600">
                        {formatTimestamp(doc.created_at)}
                      </td>
                      <td className="px-6 py-3.5 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => onSelectDocument(doc.id)}
                            className="rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                          >
                            Inspect
                          </button>
                          {doc.status === "failed" && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => void handleRetry(doc.id)}
                              className="rounded border border-amber-300 bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
                            >
                              Retry
                            </button>
                          )}
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => void handleDelete(doc)}
                            className="rounded border border-rose-200 bg-white px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50"
                          >
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
