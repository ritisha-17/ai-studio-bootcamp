export interface SourceChunk {
  source: string;
  page: number;
  chunk_id?: number | string | null;
  dense_score?: number | null;
  rerank_score?: number | null;
  excerpt?: string | null;
}

export interface RetrievalScores {
  best_dense?: number | null;
  best_rerank?: number | null;
  min_dense_threshold?: number | null;
  min_rerank_threshold?: number | null;
}

export interface CitationChipItem {
  id: string;
  label: string;
  source: string;
  page: number | null;
  raw: string;
  verified: boolean;
  chunk_id?: number | string | null;
  dense_score?: number | null;
  rerank_score?: number | null;
  excerpt?: string | null;
}

export type FeedbackRating = "up" | "down";

export interface FeedbackState {
  status: "idle" | "submitting" | "submitted" | "error";
  rating?: FeedbackRating;
  error?: string;
  createdAt?: string;
}

export interface ChatMessage {
  id: string;
  serverMessageId?: string;
  role: "user" | "assistant";
  content: string;
  questionText?: string;
  createdAt: string;
  isStreaming?: boolean;
  status?: string;
  refused?: boolean;
  blocked?: boolean;
  citations?: string[];
  citationsVerified?: boolean;
  sources?: SourceChunk[];
  retrievalScores?: RetrievalScores;
  piiEntitiesDetected?: number;
  pipeline?: string;
  llmMode?: string;
  error?: string;
  feedback?: FeedbackState;
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  pipeline_mode: string;
  pipeline_loaded: boolean;
  chunks_available: boolean;
  llm_configured: boolean;
  streaming_enabled: boolean;
  feedback_enabled: boolean;
}

export interface ParsedSSEEvent {
  event: string;
  data: Record<string, unknown>;
}
