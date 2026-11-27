import { useCallback, useEffect, useState } from "react";
import { fetchLiveness, fetchReadiness, fetchSettings } from "../api/client";
import type {
  LivenessResponse,
  PublicSettings,
  ReadinessResponse,
} from "../api/types";
import { StatusBadge } from "./StatusBadge";

export function SettingsView() {
  const [settings, setSettings] = useState<PublicSettings | null>(null);
  const [liveness, setLiveness] = useState<LivenessResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [settingsRes, liveRes, readyRes] = await Promise.all([
        fetchSettings(),
        fetchLiveness(),
        fetchReadiness(),
      ]);
      setSettings(settingsRes);
      setLiveness(liveRes);
      setReadiness(readyRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load runtime settings and health status.",
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Runtime Configuration &amp; Health
          </h2>
          <p className="text-sm text-slate-600">
            Non-secret model configuration and dependency readiness. API keys
            and credentials remain server-side in environment variables.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadAll()}
          disabled={loading}
          className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
        >
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-md border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          {error}
        </div>
      )}

      {settings && (
        <section
          aria-labelledby="model-config-heading"
          className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
        >
          <h3
            id="model-config-heading"
            className="text-sm font-semibold text-slate-900"
          >
            Models &amp; Server Settings
          </h3>
          <dl className="mt-4 grid grid-cols-1 gap-4 text-sm sm:grid-cols-2">
            <div className="rounded-md border border-slate-100 bg-slate-50 p-3">
              <dt className="text-xs uppercase text-slate-500">
                Visual Embedding Provider
              </dt>
              <dd className="mt-1 font-medium text-slate-900">
                {settings.embedding_provider} ({settings.embedding_device})
              </dd>
              <dd className="mt-0.5 text-xs text-slate-600">
                Model: {settings.embedding_model}
              </dd>
            </div>

            <div className="rounded-md border border-slate-100 bg-slate-50 p-3">
              <dt className="text-xs uppercase text-slate-500">
                Vision Answer Provider
              </dt>
              <dd className="mt-1 font-medium text-slate-900">
                {settings.answer_provider}
              </dd>
              <dd className="mt-0.5 text-xs text-slate-600">
                Model: {settings.answer_model ?? "Not configured"}
              </dd>
            </div>

            <div className="rounded-md border border-slate-100 bg-slate-50 p-3">
              <dt className="text-xs uppercase text-slate-500">MCP Server</dt>
              <dd className="mt-1 font-medium text-slate-900">
                {settings.mcp_enabled ? "Enabled" : "Disabled"}
              </dd>
            </div>

            <div className="rounded-md border border-slate-100 bg-slate-50 p-3">
              <dt className="text-xs uppercase text-slate-500">
                Configured Bounds
              </dt>
              <dd className="mt-1 text-slate-800">
                Max upload {settings.max_upload_size_mb} MB · Max{" "}
                {settings.max_pages_per_document} pages/PDF
              </dd>
              <dd className="mt-0.5 text-xs text-slate-600">
                Search default top-{settings.default_search_limit} (max{" "}
                {settings.max_search_limit})
              </dd>
            </div>
          </dl>
        </section>
      )}

      {liveness && readiness && (
        <section
          aria-labelledby="health-heading"
          className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3
              id="health-heading"
              className="text-sm font-semibold text-slate-900"
            >
              Service &amp; Dependency Readiness
            </h3>
            <div className="flex items-center gap-2 text-xs text-slate-600">
              <span>
                {liveness.service} v{liveness.version}
              </span>
              <StatusBadge status={liveness.status} />
            </div>
          </div>

          <div className="mt-4 overflow-hidden rounded-md border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead className="bg-slate-50 text-xs uppercase text-slate-500">
                <tr>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Dependency
                  </th>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Status
                  </th>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Detail
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 bg-white">
                {readiness.dependencies.map((dep) => (
                  <tr key={dep.name}>
                    <td className="px-4 py-2.5 font-medium text-slate-900">
                      {dep.name}
                    </td>
                    <td className="px-4 py-2.5">
                      <StatusBadge status={dep.status} />
                    </td>
                    <td className="px-4 py-2.5 text-slate-600">
                      {dep.detail ?? "Ready"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
