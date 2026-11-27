import { useState } from "react";
import { DocumentDetailView } from "./components/DocumentDetailView";
import { DocumentsView } from "./components/DocumentsView";
import {
  PageViewerModal,
  type PagePreviewTarget,
} from "./components/PageViewerModal";
import { SearchView } from "./components/SearchView";
import { SettingsView } from "./components/SettingsView";

type RouteState =
  | { view: "search" }
  | { view: "documents" }
  | { view: "document-detail"; documentId: string; pageNumber?: number }
  | { view: "settings" };

const NAV_ITEMS: Array<{ id: "search" | "documents" | "settings"; label: string }> =
  [
    { id: "search", label: "Search" },
    { id: "documents", label: "Documents" },
    { id: "settings", label: "Settings" },
  ];

export default function App() {
  const [route, setRoute] = useState<RouteState>({ view: "search" });
  const [previewTarget, setPreviewTarget] = useState<PagePreviewTarget | null>(
    null,
  );

  const openDocument = (documentId: string, pageNumber?: number) => {
    setRoute({ view: "document-detail", documentId, pageNumber });
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <button
            type="button"
            onClick={() => setRoute({ view: "search" })}
            className="text-left"
          >
            <h1 className="text-lg font-semibold tracking-tight text-slate-900">
              VisuRAG
            </h1>
            <p className="text-xs text-slate-600">
              Visual Document Retrieval &amp; Evidence Server
            </p>
          </button>

          <nav aria-label="Primary navigation" className="flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const active =
                route.view === item.id ||
                (item.id === "documents" && route.view === "document-detail");
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={active ? "page" : undefined}
                  onClick={() => setRoute({ view: item.id })}
                  className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
                    active
                      ? "bg-slate-900 text-white"
                      : "text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-8">
        <div className={route.view === "search" ? "block" : "hidden"}>
          <SearchView
            isActive={route.view === "search"}
            onPreviewPage={setPreviewTarget}
            onOpenDocument={openDocument}
          />
        </div>
        {route.view === "documents" && (
          <DocumentsView onSelectDocument={(id) => openDocument(id)} />
        )}
        {route.view === "document-detail" && (
          <DocumentDetailView
            documentId={route.documentId}
            initialPageNumber={route.pageNumber}
            onBack={() => setRoute({ view: "documents" })}
          />
        )}
        {route.view === "settings" && <SettingsView />}
      </main>

      <PageViewerModal
        target={previewTarget}
        onClose={() => setPreviewTarget(null)}
        onOpenDocument={openDocument}
      />
    </div>
  );
}
