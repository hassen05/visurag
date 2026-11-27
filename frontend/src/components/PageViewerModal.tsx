import { useEffect, useState } from "react";
import { resolveImageUrl } from "../api/client";

export interface PagePreviewTarget {
  documentId: string;
  filename: string;
  pageId: string;
  pageNumber: number;
  imageUrl: string;
  score?: number;
}

interface PageViewerModalProps {
  target: PagePreviewTarget | null;
  onClose: () => void;
  onOpenDocument?: (documentId: string, pageNumber: number) => void;
}

export function PageViewerModal({
  target,
  onClose,
  onOpenDocument,
}: PageViewerModalProps) {
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    setZoomed(false);
  }, [target?.pageId]);

  useEffect(() => {
    if (!target) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [target, onClose]);

  if (!target) {
    return null;
  }

  const fullImageUrl = resolveImageUrl(target.imageUrl);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`${target.filename} — Page ${target.pageNumber}`}
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/75 p-4"
      onClick={onClose}
    >
      <div
        className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-lg border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold text-slate-900">
              {target.filename}
            </h2>
            <p className="text-xs text-slate-600">
              Page {target.pageNumber}
              {target.score !== undefined &&
                ` · Ranking score: ${target.score.toFixed(4)}`}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setZoomed((prev) => !prev)}
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              {zoomed ? "Fit to window" : "Zoom 150%"}
            </button>
            {onOpenDocument && (
              <button
                type="button"
                onClick={() => {
                  onOpenDocument(target.documentId, target.pageNumber);
                  onClose();
                }}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Open in Document Detail
              </button>
            )}
            <a
              href={fullImageUrl}
              target="_blank"
              rel="noreferrer"
              className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Open original PNG
            </a>
            <button
              type="button"
              onClick={onClose}
              className="rounded-md bg-slate-900 px-3 py-1 text-xs font-medium text-white hover:bg-slate-800"
            >
              Close
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto bg-slate-100 p-4">
          <div className="flex justify-center">
            <img
              src={fullImageUrl}
              alt={`${target.filename}, page ${target.pageNumber}`}
              className={
                zoomed
                  ? "w-[150%] max-w-none rounded border border-slate-200 bg-white shadow"
                  : "max-h-[75vh] w-auto rounded border border-slate-200 bg-white shadow"
              }
            />
          </div>
        </div>
      </div>
    </div>
  );
}
