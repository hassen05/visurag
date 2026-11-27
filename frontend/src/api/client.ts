import type {
  AnswerResponse,
  DocumentDetailResponse,
  DocumentListResponse,
  DocumentRetryResponse,
  DocumentStatus,
  DocumentUploadResponse,
  HistoryListResponse,
  IngestionJob,
  LivenessResponse,
  PageRecord,
  PublicSettings,
  ReadinessResponse,
  SearchMode,
  SearchResponse,
} from "./types";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function buildUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) {
    return path;
  }
  return `${API_BASE_URL}${path}`;
}

export function resolveImageUrl(imagePathOrUrl: string): string {
  return buildUrl(imagePathOrUrl);
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    // Fall back to HTTP status text when response is not JSON.
  }
  return `Request failed with HTTP ${res.status}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(buildUrl(path), init);
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
}

export async function fetchLiveness(): Promise<LivenessResponse> {
  return requestJson<LivenessResponse>("/health/live");
}

export async function fetchReadiness(): Promise<ReadinessResponse> {
  const res = await fetch(buildUrl("/health/ready"));
  if (res.status !== 200 && res.status !== 503) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as ReadinessResponse;
}

export async function fetchSettings(): Promise<PublicSettings> {
  return requestJson<PublicSettings>("/api/v1/settings");
}

export async function listDocuments(
  status?: DocumentStatus,
): Promise<DocumentListResponse> {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return requestJson<DocumentListResponse>(`/api/v1/documents${query}`);
}

export async function uploadDocument(
  file: File,
): Promise<DocumentUploadResponse> {
  const form = new FormData();
  form.append("file", file, file.name);
  return requestJson<DocumentUploadResponse>("/api/v1/documents", {
    method: "POST",
    body: form,
  });
}

export async function getDocumentDetail(
  documentId: string,
): Promise<DocumentDetailResponse> {
  return requestJson<DocumentDetailResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}`,
  );
}

export async function retryDocument(
  documentId: string,
): Promise<DocumentRetryResponse> {
  return requestJson<DocumentRetryResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/retry`,
    { method: "POST" },
  );
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(
    buildUrl(`/api/v1/documents/${encodeURIComponent(documentId)}`),
    { method: "DELETE" },
  );
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
}

export async function getJob(jobId: string): Promise<IngestionJob> {
  return requestJson<IngestionJob>(`/api/v1/jobs/${encodeURIComponent(jobId)}`);
}

export async function getPage(pageId: string): Promise<PageRecord> {
  return requestJson<PageRecord>(`/api/v1/pages/${encodeURIComponent(pageId)}`);
}

export async function searchDocuments(params: {
  query: string;
  limit: number;
  document_ids: string[];
  mode?: SearchMode;
}): Promise<SearchResponse> {
  return requestJson<SearchResponse>("/api/v1/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function askQuestion(params: {
  query: string;
  limit: number;
  document_ids: string[];
  mode?: SearchMode;
}): Promise<AnswerResponse> {
  return requestJson<AnswerResponse>("/api/v1/answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
}

export async function listHistory(limit = 30): Promise<HistoryListResponse> {
  return requestJson<HistoryListResponse>(`/api/v1/history?limit=${limit}`);
}

export async function deleteHistoryEntry(entryId: string): Promise<void> {
  const res = await fetch(
    buildUrl(`/api/v1/history/${encodeURIComponent(entryId)}`),
    { method: "DELETE" },
  );
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
}

export async function clearHistory(): Promise<{ deleted: number }> {
  return requestJson<{ deleted: number }>("/api/v1/history", {
    method: "DELETE",
  });
}
