export type HealthStatus = "ok" | "degraded" | "unavailable";
export type DocumentStatus = "queued" | "processing" | "ready" | "failed";
export type JobStatus = "queued" | "processing" | "ready" | "failed";
export type VisualIndexStatus = "pending" | "indexed" | "failed";
export type RetrievalMethod =
  | "visual"
  | "visual_mock"
  | "text"
  | "hybrid"
  | "hybrid_mock";
export type SearchMode = "visual" | "text" | "hybrid";

export interface DependencyHealth {
  name: string;
  status: HealthStatus;
  detail?: string | null;
}

export interface LivenessResponse {
  status: HealthStatus;
  service: string;
  version: string;
}

export interface ReadinessResponse {
  status: HealthStatus;
  dependencies: DependencyHealth[];
}

export interface DocumentRecord {
  id: string;
  filename: string;
  content_sha256: string;
  mime_type: string;
  file_size_bytes: number;
  page_count: number;
  status: DocumentStatus;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface IngestionJob {
  id: string;
  document_id: string;
  status: JobStatus;
  progress_current: number;
  progress_total: number;
  error_message: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface PageRecord {
  id: string;
  document_id: string;
  page_number: number;
  width: number;
  height: number;
  visual_index_status: VisualIndexStatus;
  image_url: string;
  created_at: string;
}

export interface DocumentUploadResponse {
  document: DocumentRecord;
  job: IngestionJob;
  deduplicated: boolean;
}

export interface DocumentRetryResponse {
  document: DocumentRecord;
  job: IngestionJob;
}

export interface DocumentListResponse {
  documents: DocumentRecord[];
  count: number;
}

export interface DocumentDetailResponse {
  document: DocumentRecord;
  latest_job: IngestionJob | null;
  pages: PageRecord[];
}

export interface SearchResult {
  document_id: string;
  filename: string;
  page_id: string;
  page_number: number;
  score: number;
  image_url: string;
  matched_text: string | null;
  retrieval_method: RetrievalMethod;
}

export interface SearchResponse {
  query: string;
  results: SearchResult[];
  retrieval_method: RetrievalMethod;
  is_mock: boolean;
  embedding_provider: string;
  embedding_model: string;
  score_note: string;
}

export interface Citation {
  document_id: string;
  filename: string;
  page_id: string;
  page_number: number;
}

export type AnswerStatus =
  | "answered"
  | "insufficient_evidence"
  | "provider_not_configured";

export interface AnswerResponse {
  query: string;
  status: AnswerStatus;
  answer: string | null;
  message: string | null;
  citations: Citation[];
  evidence: SearchResult[];
  is_mock_retrieval: boolean;
  answer_provider: string;
  answer_model: string | null;
}

export interface PublicSettings {
  env: string;
  embedding_provider: string;
  embedding_model: string;
  embedding_device: string;
  answer_provider: string;
  answer_model: string | null;
  mcp_enabled: boolean;
  max_upload_size_mb: number;
  max_pages_per_document: number;
  default_search_limit: number;
  max_search_limit: number;
}

export type HistoryKind = "search" | "answer";

export interface HistoryEntry {
  id: string;
  query: string;
  kind: HistoryKind;
  mode: SearchMode;
  limit: number;
  document_ids: string[];
  status: string;
  answer: string | null;
  message: string | null;
  citations: Citation[];
  evidence: SearchResult[];
  is_mock_retrieval: boolean;
  retrieval_method: RetrievalMethod;
  provider_name: string | null;
  model_name: string | null;
  created_at: string;
}

export interface HistoryListResponse {
  entries: HistoryEntry[];
  count: number;
}
