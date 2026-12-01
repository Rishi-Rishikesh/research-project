import type {
  AnalysisRequest,
  AnalysisResponse,
  APIErrorBody,
  ChatMessageResponse,
  CitationResolution,
  Conversation,
  ConversationHistory,
  EvidenceSearchRequest,
  EvidenceSearchResponse,
  FeedbackRequest,
  FeedbackResponse,
  HealthResponse,
  AnalyticsResponse,
  DatasetSummary,
  DatasetPostsResponse,
  DatasetUploadResponse,
} from "./types";

const configuredBase = import.meta.env.VITE_API_BASE_URL?.trim();
export const API_BASE_URL = (configuredBase || "http://127.0.0.1:8000").replace(/\/$/, "");

export class APIError extends Error {
  readonly status?: number;
  readonly code?: string;
  readonly retryable: boolean;
  readonly payload?: unknown;

  constructor(
    message: string,
    status?: number,
    code?: string,
    retryable = false,
    payload?: unknown,
  ) {
    super(message);
    this.name = "APIError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
    this.payload = payload;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        ...(init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
    });
  } catch {
    throw new APIError("Could not reach the TruthLens API. Check that the backend is running.");
  }

  const payload = await response.json().catch(() => undefined) as T | APIErrorBody | undefined;
  if (!response.ok) {
    const body = payload as APIErrorBody | undefined;
    const detail = Array.isArray(body?.detail)
      ? body.detail.map((item) => item.msg).filter(Boolean).join("; ")
      : body?.detail;
    throw new APIError(
      body?.error?.message || detail || `The API request failed (${response.status}).`,
      response.status,
      body?.error?.code,
      body?.error?.retryable,
      payload,
    );
  }
  return payload as T;
}

const json = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isAnalysisResponse(value: unknown): value is AnalysisResponse {
  if (!isRecord(value)) return false;
  const nullableString = (item: unknown) => item === null || typeof item === "string";
  return typeof value.analysis_id === "string" && value.analysis_id.length > 0
    && typeof value.content_id === "string" && value.content_id.length > 0
    && nullableString(value.dataset_id)
    && typeof value.explanation === "string"
    && Array.isArray(value.evidence)
    && nullableString(value.prediction)
    && nullableString(value.ground_truth_label)
    && (value.credibility_score === null || (typeof value.credibility_score === "number" && Number.isFinite(value.credibility_score)))
    && (value.xai_outputs === null || isRecord(value.xai_outputs))
    && (value.grounded_generation === null || isRecord(value.grounded_generation))
    && typeof value.abstained === "boolean"
    && Array.isArray(value.warnings) && value.warnings.every((warning) => typeof warning === "string");
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  listDatasets: async () => (await request<{ datasets: DatasetSummary[] }>("/api/v1/datasets")).datasets,

  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DatasetUploadResponse>("/api/v1/datasets/upload", { method: "POST", body: form });
  },

  listDatasetPosts: (datasetId: string, limit = 100, offset = 0) =>
    request<DatasetPostsResponse>(`/api/v1/datasets/${encodeURIComponent(datasetId)}/posts?limit=${limit}&offset=${offset}`),

  analyze: async (body: AnalysisRequest) => {
    const result: unknown = await request<unknown>("/api/v1/analysis/explanations", json(body));
    if (!isAnalysisResponse(result)) {
      throw new APIError("The API returned an invalid analysis response.");
    }
    if (body.content_id && result.content_id !== body.content_id) {
      throw new APIError("The analysis response belongs to a different post.");
    }
    if (body.dataset_id && result.dataset_id !== body.dataset_id) {
      throw new APIError("The analysis response belongs to a different dataset.");
    }
    return result;
  },

  searchEvidence: (body: EvidenceSearchRequest) =>
    request<EvidenceSearchResponse>("/api/v1/evidence/search", json(body)),

  createConversation: (context?: { dataset_id?: string; content_id?: string; analysis_id?: string }) =>
    request<Conversation>("/api/v1/conversations", json(context || {})),

  listConversations: (limit = 50, offset = 0) =>
    request<Conversation[]>(`/api/v1/conversations?limit=${limit}&offset=${offset}`),

  analytics: () => request<AnalyticsResponse>("/api/v1/analytics"),

  sendMessage: async (conversationId: string, message: string) => {
    try {
      return await request<ChatMessageResponse>(
        `/api/v1/conversations/${encodeURIComponent(conversationId)}/messages`,
        json({ message }),
      );
    } catch (error) {
      // The backend returns a persisted failed assistant turn with status 502.
      // Keep it in the transcript instead of treating it like a transport error.
      if (error instanceof APIError && error.status === 502 && error.payload && typeof error.payload === "object" && "assistant_turn" in error.payload) {
        return error.payload as ChatMessageResponse;
      }
      throw error;
    }
  },

  getConversationHistory: (conversationId: string) =>
    request<ConversationHistory>(
      `/api/v1/conversations/${encodeURIComponent(conversationId)}/history`,
    ),

  resolveCitations: (conversationId: string, assistantTurnId: string) =>
    request<CitationResolution>(
      `/api/v1/conversations/${encodeURIComponent(conversationId)}/turns/${encodeURIComponent(assistantTurnId)}/citations`,
    ),

  submitFeedback: (body: FeedbackRequest) =>
    request<FeedbackResponse>("/api/v1/feedback", json(body)),
};
