export type ConversationStatus = "active" | "closed";
export type ChatRole = "user" | "assistant";
export type GenerationStatus =
  | "not_applicable"
  | "pending"
  | "succeeded"
  | "abstained"
  | "failed";
export type ClaimSupportStatus = "supported" | "unsupported" | "unverifiable";

export interface HealthResponse {
  status: "ok";
  service: string;
  api_version: string;
}

export interface DatasetSummary {
  dataset_id: string;
  name: string;
  provenance: Record<string, unknown>;
  created_at: string | null;
  content_count: number;
}

export interface DatasetUploadResponse {
  dataset_id: string;
  name: string;
  content_count: number;
  duplicate_rows: number;
  skipped_rows: number;
  text_column: string;
  label_column: string | null;
  warnings: string[];
}

export interface DatasetPost {
  content_id: string;
  dataset_id: string;
  content: string;
  ground_truth_label: string | null;
  prediction: string | null;
  source_url: string | null;
  metadata: Record<string, unknown>;
}

export interface DatasetPostsResponse {
  dataset_id: string;
  total: number;
  limit: number;
  offset: number;
  posts: DatasetPost[];
}

export interface AnalysisRequest {
  content: string;
  question?: string;
  dataset_id?: string;
  source_url?: string;
  content_id?: string;
}

export interface EvidenceRecord {
  evidence_id: string;
  content_id?: string | null;
  dataset_id?: string | null;
  modality?: "text" | "image" | "video" | "audio" | "meme";
  evidence_type?: "text" | "ocr" | "transcript" | "visual_description";
  extracted_content: string;
  source_url?: string | null;
  source_title?: string | null;
  source_name?: string | null;
  metadata?: Record<string, unknown>;
  processing_model?: string | null;
  processing_status?: "pending" | "succeeded" | "failed";
  similarity?: number;
  cosine_distance?: number;
  distance?: number;
  reranking_score?: number;
  [key: string]: unknown;
}

export interface ClaimCitation {
  evidence_id: string;
}

export interface GroundedClaim {
  claim: string;
  support_status: ClaimSupportStatus;
  citations: ClaimCitation[];
  provenance: Array<Record<string, unknown>>;
  reason: string;
}

export interface GroundedGeneration {
  explanation: string;
  evidence_ids: string[];
  claims: GroundedClaim[];
  warnings: string[];
  abstained: boolean;
  prompt_budget?: {
    prompt_tokens?: number | null;
    token_count_exact?: boolean | null;
    context_window_tokens?: number | null;
    context_window_verified?: boolean | null;
    reserved_output_tokens?: number | null;
    safety_margin_tokens?: number | null;
    enforced?: boolean;
  };
}

export interface AnalysisResponse {
  analysis_id: string;
  content_id: string;
  dataset_id: string | null;
  ground_truth_label: string | null;
  submitted_source_url?: string | null;
  explanation: string;
  evidence: EvidenceRecord[];
  prediction: string | null;
  credibility_score: number | null;
  xai_outputs: Record<string, unknown> | null;
  grounded_generation: GroundedGeneration | null;
  abstained: boolean;
  warnings: string[];
}

export interface EvidenceSearchRequest {
  query: string;
  dataset_id?: string;
  top_k?: number;
  modality?: "text" | "image";
}

export interface EvidenceSearchResponse {
  query: string;
  dataset_id: string | null;
  count: number;
  score_semantics: string;
  results: EvidenceRecord[];
}

export interface Conversation {
  conversation_id: string;
  created_at: string;
  updated_at: string;
  dataset_id: string | null;
  content_id: string | null;
  analysis_id: string | null;
  status: ConversationStatus;
}

export interface ChatTurn {
  turn_id: string;
  conversation_id: string;
  sequence: number;
  role: ChatRole;
  content: string;
  timestamp: string;
  evidence_ids: string[];
  evidence_snapshot: EvidenceRecord[];
  generation_status: GenerationStatus;
  warnings?: string[];
}

export interface ConversationHistory {
  conversation: Conversation;
  turns: ChatTurn[];
}

export interface ChatbotError {
  code:
    | "provider_configuration"
    | "provider_unavailable"
    | "request_timeout"
    | "model_loading_failure"
    | "generation_failure"
    | "invalid_provider_response"
    | "request_failed";
  message: string;
  retryable: boolean;
}

export interface ChatMessageResponse {
  conversation_id: string;
  user_turn: ChatTurn;
  assistant_turn: ChatTurn;
  explanation?: string | null;
  claims: GroundedClaim[];
  evidence_ids: string[];
  warnings: string[];
  abstained: boolean;
  retrieval_query?: string | null;
  follow_up: boolean;
  generation_status: "succeeded" | "abstained" | "failed";
  error?: ChatbotError | null;
}

export type CitationReferenceStatus =
  | "resolved"
  | "missing_snapshot"
  | "invalid_reference";

export interface ResolvedCitation {
  evidence_id: string;
  source_identifier?: string | null;
  source_name?: string | null;
  source_url?: string | null;
  evidence_excerpt?: string | null;
  provenance: Record<string, unknown>;
  extraction_method?: string | null;
  processing_model?: string | null;
  dataset_id?: string | null;
  citation_status: CitationReferenceStatus;
}

export interface CitationResolution {
  assistant_turn_id: string;
  conversation_id: string;
  generation_status?: GenerationStatus | null;
  resolution_status: "resolved" | "partial" | "invalid_turn" | "not_citable";
  citations: ResolvedCitation[];
}

export interface FeedbackRequest {
  rating: number;
  comment?: string;
  content_id?: string;
  conversation_id?: string;
  assistant_turn_id?: string;
  analysis_id?: string;
}

export interface FeedbackResponse {
  feedback_id: string;
  created_at: string;
}

export interface APIErrorBody {
  error?: {
    code?: string;
    message?: string;
    retryable?: boolean;
  };
  detail?: string | Array<{ msg?: string }>;
}

export interface AnalyticsResponse {
  analysis_count: number;
  conversation_count: number;
}
