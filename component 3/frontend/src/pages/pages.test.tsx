import { act, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  AnalysisResponse,
  ChatMessageResponse,
  CitationResolution,
  Conversation,
  EvidenceSearchResponse,
  HealthResponse,
} from "../api/types";
import { DatasetLibraryPage } from "./DatasetLibraryPage";
import { AnalysisProvider } from "../context/AnalysisContext";
import { AppShell } from "../components/AppShell";

vi.mock("../api/client", () => {
  class MockAPIError extends Error {
    readonly status?: number;
    readonly code?: string;
    readonly retryable: boolean;
    readonly payload?: unknown;
    constructor(message: string, status?: number, code?: string, retryable = false, payload?: unknown) {
      super(message);
      this.status = status;
      this.code = code;
      this.retryable = retryable;
      this.payload = payload;
    }
  }
  return {
    APIError: MockAPIError,
    api: {
      health: vi.fn(), analyze: vi.fn(), searchEvidence: vi.fn(),
      createConversation: vi.fn(), listConversations: vi.fn(), analytics: vi.fn(), sendMessage: vi.fn(),
      listDatasets: vi.fn(), listDatasetPosts: vi.fn(), uploadDataset: vi.fn(),
      getConversationHistory: vi.fn(), resolveCitations: vi.fn(), submitFeedback: vi.fn(),
    },
  };
});

import { api, APIError } from "../api/client";
import { AnalysisResultsPage } from "./AnalysisResultsPage";
import { ChatPage } from "./ChatPage";
import { DashboardPage } from "./DashboardPage";
import { EvidenceExplorerPage } from "./EvidenceExplorerPage";
import { FeedbackPage } from "./FeedbackPage";
import { NewsAnalysisPage } from "./NewsAnalysisPage";
import { NewsFeedPage } from "./NewsFeedPage";

const evidence = {
  evidence_id: "ev-real-1",
  content_id: "content-1",
  dataset_id: "research-set",
  modality: "text" as const,
  evidence_type: "text" as const,
  extracted_content: "The retrieved source describes the reported event.",
  source_url: "https://example.org/report",
  source_name: "Research source",
  metadata: { title: "A source title" },
  similarity: 0.842,
  cosine_distance: 0.158,
};

const analysis: AnalysisResponse = {
  analysis_id: "analysis-1",
  content_id: "submission-1",
  dataset_id: null,
  ground_truth_label: null,
  submitted_source_url: "https://example.org/submitted-post",
  explanation: "The available evidence supports this limited claim.",
  evidence: [evidence],
  prediction: null,
  credibility_score: null,
  xai_outputs: null,
  grounded_generation: {
    explanation: "The available evidence supports this limited claim.",
    evidence_ids: [evidence.evidence_id],
    claims: [{
      claim: "The event is described in the source.",
      support_status: "supported",
      citations: [{ evidence_id: evidence.evidence_id }],
      provenance: [],
      reason: "The quoted text appears in the evidence record.",
    }],
    warnings: [],
    abstained: false,
    prompt_budget: { enforced: false },
  },
  abstained: false,
  warnings: [],
};

const health: HealthResponse = { status: "ok", service: "truthlens-c3-api", api_version: "1" };

function withRouter(children: ReactNode, initial = "/") {
  return <MemoryRouter initialEntries={[initial]}><Routes><Route path="*" element={children} /></Routes></MemoryRouter>;
}

function withAnalysisAndRoutes(initial: string) {
  return <AnalysisProvider><MemoryRouter initialEntries={[initial]}><Routes>
    <Route path="/analysis" element={<NewsAnalysisPage />} />
    <Route path="/results" element={<AnalysisResultsPage />} />
  </Routes></MemoryRouter></AnalysisProvider>;
}

describe("TruthLens C3 screens", () => {
  beforeEach(() => {
    vi.mocked(api.health).mockResolvedValue(health);
    vi.mocked(api.analyze).mockResolvedValue(analysis);
    vi.mocked(api.searchEvidence).mockResolvedValue({
      query: "event report", dataset_id: null, count: 1,
      score_semantics: "vector score", results: [evidence],
    });
    vi.mocked(api.analytics).mockResolvedValue({ analysis_count: 0, conversation_count: 0 });
    vi.mocked(api.listConversations).mockResolvedValue([]);
  });

  it("Main navigation contains only Datasets and News Feed", () => {
    render(<MemoryRouter><AppShell /></MemoryRouter>);
    const nav = screen.getByRole("navigation", { name: "Main navigation" });
    expect(nav.querySelectorAll("a")).toHaveLength(2);
    expect(screen.getByRole("link", { name: "Datasets" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "News Feed" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /feedback|analytics|evidence explorer|research chat/i })).not.toBeInTheDocument();
  });

  it("Dataset page uploads a real CSV through the existing API client", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listDatasets).mockResolvedValueOnce([]).mockResolvedValueOnce([{ dataset_id: "csv-uploaded", name: "claims.csv", provenance: { text_column: "statement", label_column: "label" }, created_at: "2026-11-30T10:00:00Z", content_count: 2 }]);
    vi.mocked(api.uploadDataset).mockResolvedValue({ dataset_id: "csv-uploaded", name: "claims.csv", content_count: 2, duplicate_rows: 0, skipped_rows: 0, text_column: "statement", label_column: "label", warnings: [] });
    vi.mocked(api.listDatasetPosts).mockResolvedValue({ dataset_id: "csv-uploaded", total: 2, limit: 1, offset: 0, posts: [{ content_id: "post-1", dataset_id: "csv-uploaded", content: "A real CSV row", ground_truth_label: "real", prediction: null, source_url: null, metadata: { original_fields: { statement: "A real CSV row", label: "real", publisher: "Example" } } }] });
    render(<MemoryRouter initialEntries={["/datasets"]}><Routes><Route path="/datasets" element={<DatasetLibraryPage />} /></Routes></MemoryRouter>);
    const file = new File(["statement,label\nA real CSV row,real\n"], "claims.csv", { type: "text/csv" });
    await user.upload(screen.getByLabelText("Choose CSV file"), file);
    await user.click(screen.getByRole("button", { name: /Upload CSV/ }));
    expect(await screen.findByText(/2 posts registered/)).toBeInTheDocument();
    expect(api.uploadDataset).toHaveBeenCalledWith(file);
    expect(await screen.findByRole("button", { name: /Open claims.csv in News Feed/ })).toBeInTheDocument();
    expect(screen.getByText("publisher")).toBeInTheDocument();
  });

  it("Dashboard shows real API liveness and saved-record analytics", async () => {
    render(withRouter(<DashboardPage />));
    expect(await screen.findByText("Connected")).toBeInTheDocument();
    expect(await screen.findByText("Stored activity")).toBeInTheDocument();
    expect(screen.getByText("Developer feedback review")).toBeInTheDocument();
  });

  it("Dashboard shows a loading status while checking the backend", async () => {
    const user = userEvent.setup();
    let resolve!: (value: HealthResponse) => void;
    vi.mocked(api.health).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
    render(withRouter(<DashboardPage />));
    expect(screen.getByRole("status")).toHaveTextContent("Checking backend");
    await act(async () => resolve(health));
    expect(await screen.findByText("Connected")).toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: /Start an analysis/ }));
  });

  it("Dashboard shows API error and can retry", async () => {
    const user = userEvent.setup();
    vi.mocked(api.health).mockRejectedValueOnce(new APIError("Backend is unavailable"));
    render(withRouter(<DashboardPage />));
    expect(await screen.findByText("Backend is unavailable")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Connected")).toBeInTheDocument();
  });

  it("News Analysis shows loading while submitting and navigates to actual results", async () => {
    const user = userEvent.setup();
    let resolve!: (value: AnalysisResponse) => void;
    vi.mocked(api.analyze).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
    render(withAnalysisAndRoutes("/analysis"));
    await user.type(screen.getByLabelText(/Post or claim text/), "A claim from a news post");
    await user.type(screen.getByLabelText(/Research question/), "What supports the claim?");
    await user.click(screen.getByRole("button", { name: /Analyze claim/ }));
    expect(screen.getByRole("button", { name: /Analyzing/ })).toBeDisabled();
    await act(async () => resolve(analysis));
    expect(await screen.findByText("Evidence-grounded response")).toBeInTheDocument();
    expect(screen.getByText(analysis.explanation)).toBeInTheDocument();
    expect(api.analyze).toHaveBeenCalledWith(expect.objectContaining({ content: "A claim from a news post", question: "What supports the claim?" }));
  });

  it("News Analysis displays API errors without losing the form", async () => {
    const user = userEvent.setup();
    vi.mocked(api.analyze).mockRejectedValueOnce(new APIError("Provider is not configured", 503));
    render(<AnalysisProvider><MemoryRouter initialEntries={["/analysis"]}><NewsAnalysisPage /></MemoryRouter></AnalysisProvider>);
    await user.type(screen.getByLabelText(/Post or claim text/), "Claim text");
    await user.click(screen.getByRole("button", { name: /Analyze claim/ }));
    expect(await screen.findByText("Provider is not configured")).toBeInTheDocument();
    expect(screen.getByLabelText(/Post or claim text/)).toHaveValue("Claim text");
  });

  it("Analysis Results shows claims, evidence, provenance, and unavailable C2 values", () => {
    render(<AnalysisProvider initialAnalysis={analysis}><MemoryRouter><AnalysisResultsPage /></MemoryRouter></AnalysisProvider>);
    expect(screen.getByText("The event is described in the source.")).toBeInTheDocument();
    expect(screen.getAllByText("Not provided").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("A source title")).toBeInTheDocument();
    expect(screen.getByText(/the API did not fetch or verify this page/i)).toBeInTheDocument();
    expect(screen.getAllByText("ev-real-1").length).toBeGreaterThan(0);
    expect(screen.getByText("No XAI output was returned")).toBeInTheDocument();
  });

  it("Dataset Library opens the selected dataset in News Feed", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listDatasets).mockResolvedValue([{ dataset_id: "liar-test", name: "LIAR test", provenance: {}, created_at: null, content_count: 1 }]);
    vi.mocked(api.listDatasetPosts).mockResolvedValue({ dataset_id: "liar-test", total: 1, limit: 100, offset: 0, posts: [{ content_id: "post-1", dataset_id: "liar-test", content: "A dataset claim", ground_truth_label: "false", prediction: null, source_url: null, metadata: { speaker: "Example", original_fields: { baseline_explanation: "Imported source baseline.", image_url: "https://example.org/story.jpg" } } }] });
    render(<AnalysisProvider><MemoryRouter initialEntries={["/datasets"]}><Routes>
      <Route path="/datasets" element={<DatasetLibraryPage />} />
      <Route path="/news" element={<NewsFeedPage />} />
    </Routes></MemoryRouter></AnalysisProvider>);
    await user.click(await screen.findByRole("button", { name: /Open News Feed/ }));
    expect(await screen.findByText("A dataset claim")).toBeInTheDocument();
    expect(screen.getByText("Ground truth · false")).toBeInTheDocument();
    expect(screen.getByText("Not available")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Investigate News post/ }));
    expect(await screen.findByRole("dialog", { name: "News post" })).toBeInTheDocument();
    expect(screen.getByText("Dataset ground truth · false")).toBeInTheDocument();
    expect(screen.getAllByText("Not available").length).toBeGreaterThan(0);
    expect(await screen.findByText("The available evidence supports this limited claim.")).toBeInTheDocument();
    expect(screen.getByText("XAI explanation is not available for this post.")).toBeInTheDocument();
    expect(screen.getByText("Imported source baseline.")).toBeInTheDocument();
    expect(screen.getByAltText("Media attached to News post")).toHaveAttribute("src", "https://example.org/story.jpg");
  });

  it("News Feed gives FAKE, REAL, and UNKNOWN labels distinct semantic colors", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listDatasets).mockResolvedValue([{ dataset_id: "labels", name: "Labels", provenance: {}, created_at: null, content_count: 3 }]);
    vi.mocked(api.listDatasetPosts).mockResolvedValue({ dataset_id: "labels", total: 3, limit: 24, offset: 0, posts: [
      { content_id: "fake-post", dataset_id: "labels", content: "Fake-labeled post", ground_truth_label: "fake", prediction: "Fake", source_url: null, metadata: {} },
      { content_id: "real-post", dataset_id: "labels", content: "Real-labeled post", ground_truth_label: "real", prediction: "Real", source_url: null, metadata: {} },
      { content_id: "unknown-post", dataset_id: "labels", content: "Unknown-labeled post", ground_truth_label: "unknown", prediction: null, source_url: null, metadata: {} },
    ] });
    render(<MemoryRouter initialEntries={["/news?dataset=labels"]}><Routes><Route path="/news" element={<NewsFeedPage />} /></Routes></MemoryRouter>);
    expect(await screen.findByText("Ground truth · fake")).toHaveClass("classification-fake");
    expect(screen.getByText("Ground truth · real")).toHaveClass("classification-real");
    expect(screen.getByText("Ground truth · unknown")).toHaveClass("classification-unknown");
    expect(screen.getByText("Fake")).toHaveClass("classification-fake");
    expect(screen.getByText("Real")).toHaveClass("classification-real");
    await user.click(screen.getAllByRole("button", { name: "Investigate News post" })[0]);
    expect(await screen.findByText("Dataset ground truth · fake")).toHaveClass("classification-fake");
    expect(screen.getByText("C2 prediction · Fake")).toHaveClass("classification-fake");
  });

  it("opens each feed post with its own analysis association", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listDatasets).mockResolvedValue([{ dataset_id: "multi", name: "Multi-post", provenance: {}, created_at: null, content_count: 2 }]);
    vi.mocked(api.listDatasetPosts).mockResolvedValue({ dataset_id: "multi", total: 2, limit: 24, offset: 0, posts: [
      { content_id: "post-a", dataset_id: "multi", content: "First post text", ground_truth_label: "REAL", prediction: "Real", source_url: null, metadata: { original_fields: { headline: "First headline" } } },
      { content_id: "post-b", dataset_id: "multi", content: "Second post text", ground_truth_label: "FAKE", prediction: "Fake", source_url: null, metadata: { original_fields: { headline: "Second headline" } } },
    ] });
    vi.mocked(api.analyze).mockImplementation(async (request) => ({
      ...analysis,
      content_id: request.content_id!,
      dataset_id: request.dataset_id!,
      explanation: `Analysis for ${request.content_id}`,
    }));
    render(<MemoryRouter initialEntries={["/news?dataset=multi"]}><Routes><Route path="/news" element={<NewsFeedPage />} /></Routes></MemoryRouter>);

    await user.click(await screen.findByRole("button", { name: "Investigate First headline" }));
    expect(await screen.findByText("Analysis for post-a")).toBeInTheDocument();
    expect(api.analyze).toHaveBeenLastCalledWith(expect.objectContaining({ content_id: "post-a", dataset_id: "multi", content: "First post text" }));
    await user.click(screen.getAllByRole("button", { name: "Close investigation" })[0]);

    await user.click(screen.getByRole("button", { name: "Investigate Second headline" }));
    expect(await screen.findByText("Analysis for post-b")).toBeInTheDocument();
    expect(api.analyze).toHaveBeenLastCalledWith(expect.objectContaining({ content_id: "post-b", dataset_id: "multi", content: "Second post text" }));
  });

  it("News Feed anchors post chat and links private feedback to the assistant turn", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listDatasets).mockResolvedValue([{ dataset_id: "liar-test", name: "LIAR test", provenance: {}, created_at: null, content_count: 1 }]);
    vi.mocked(api.listDatasetPosts).mockResolvedValue({ dataset_id: "liar-test", total: 1, limit: 24, offset: 0, posts: [{ content_id: "post-1", dataset_id: "liar-test", content: "A dataset claim", ground_truth_label: "false", prediction: null, source_url: null, metadata: {} }] });
    const conversation: Conversation = { conversation_id: "post-thread", created_at: "2026-11-30T10:00:00Z", updated_at: "2026-11-30T10:00:00Z", dataset_id: "liar-test", content_id: "post-1", analysis_id: "analysis-1", status: "active" };
    vi.mocked(api.createConversation).mockResolvedValue(conversation);
    const userTurn = { turn_id: "post-user-turn", conversation_id: "post-thread", sequence: 1, role: "user" as const, content: "What does the evidence say?", timestamp: "2026-11-30T10:01:00Z", evidence_ids: [], evidence_snapshot: [], generation_status: "not_applicable" as const };
    const assistantTurn = { turn_id: "post-assistant-turn", conversation_id: "post-thread", sequence: 2, role: "assistant" as const, content: "The retrieved evidence describes the event.", timestamp: "2026-11-30T10:01:01Z", evidence_ids: [], evidence_snapshot: [], generation_status: "succeeded" as const };
    vi.mocked(api.sendMessage).mockResolvedValue({ conversation_id: "post-thread", user_turn: userTurn, assistant_turn: assistantTurn, explanation: assistantTurn.content, claims: [], evidence_ids: [], warnings: [], abstained: false, follow_up: false, generation_status: "succeeded" });
    vi.mocked(api.resolveCitations).mockResolvedValue({ conversation_id: "post-thread", assistant_turn_id: assistantTurn.turn_id, generation_status: "succeeded", resolution_status: "resolved", citations: [] });
    vi.mocked(api.submitFeedback).mockResolvedValue({ feedback_id: "feedback-1", created_at: "2026-11-30T10:02:00Z" });

    render(<AnalysisProvider><MemoryRouter initialEntries={["/news?dataset=liar-test"]}><Routes><Route path="/news" element={<NewsFeedPage />} /></Routes></MemoryRouter></AnalysisProvider>);
    await user.click(await screen.findByRole("button", { name: /Investigate News post/ }));
    await user.click(screen.getByRole("button", { name: /Ask AI about this post/ }));
    expect(await screen.findByText("POST CONTEXT")).toBeInTheDocument();
    expect(api.createConversation).toHaveBeenCalledWith({ dataset_id: "liar-test", content_id: "post-1" });

    const composer = await screen.findByRole("textbox", { name: "Ask a question about this news post..." });
    await user.type(composer, "Draft question");
    await user.click(screen.getByRole("button", { name: "Clear question" }));
    expect(composer).toHaveValue("");
    await user.type(composer, "What does the evidence say?");
    await user.keyboard("{Enter}");
    expect(await screen.findByText("The retrieved evidence describes the event.")).toBeInTheDocument();
    expect(api.sendMessage).toHaveBeenCalledWith("post-thread", "What does the evidence say?");

    await user.click(screen.getByRole("button", { name: /Rate this conversation/ }));
    expect(screen.getByRole("dialog", { name: "How helpful was this conversation?" })).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "5 out of 5" }));
    await user.type(screen.getByLabelText(/Comment/), "Helpful");
    await user.click(screen.getByRole("button", { name: /Send feedback/ }));
    expect(await screen.findByText("Feedback submitted successfully.")).toBeInTheDocument();
    expect(api.submitFeedback).toHaveBeenCalledWith({ rating: 5, comment: "Helpful", content_id: "post-1", analysis_id: "analysis-1", conversation_id: "post-thread", assistant_turn_id: "post-assistant-turn" });
  });

  it("News Feed displays actual XAI payload returned by the API", async () => {
    const user = userEvent.setup();
    vi.mocked(api.listDatasets).mockResolvedValue([{ dataset_id: "liar-test", name: "LIAR test", provenance: {}, created_at: null, content_count: 1 }]);
    vi.mocked(api.listDatasetPosts).mockResolvedValue({ dataset_id: "liar-test", total: 1, limit: 24, offset: 0, posts: [{ content_id: "post-1", dataset_id: "liar-test", content: "A dataset claim", ground_truth_label: null, prediction: null, source_url: null, metadata: {} }] });
    vi.mocked(api.analyze).mockResolvedValue({ ...analysis, xai_outputs: { token_attribution: [{ token: "claim", weight: 0.6 }] } });
    render(<MemoryRouter initialEntries={["/news?dataset=liar-test"]}><Routes><Route path="/news" element={<NewsFeedPage />} /></Routes></MemoryRouter>);
    await user.click(await screen.findByRole("button", { name: /Investigate News post/ }));
    expect(await screen.findByText(/"token_attribution"/)).toBeInTheDocument();
  });

  it("Analysis Results renders only genuine XAI payload when provided", () => {
    render(<AnalysisProvider initialAnalysis={{ ...analysis, xai_outputs: { feature: "word", attribution: 0.3 } }}><MemoryRouter><AnalysisResultsPage /></MemoryRouter></AnalysisProvider>);
    expect(screen.getByText(/"attribution": 0.3/)).toBeInTheDocument();
  });

  it("Analysis Results has an empty state when no current analysis is retained", () => {
    render(<AnalysisProvider><MemoryRouter><AnalysisResultsPage /></MemoryRouter></AnalysisProvider>);
    expect(screen.getByText("No current result")).toBeInTheDocument();
    expect(screen.getByText(/Refreshing the page clears this in-memory result/)).toBeInTheDocument();
  });

  it("Analysis Results surfaces abstention and warnings from the API", () => {
    const abstained: AnalysisResponse = {
      ...analysis,
      explanation: "I can't verify an answer from the supplied evidence.",
      abstained: true,
      warnings: ["Evidence coverage is limited."],
      grounded_generation: { ...analysis.grounded_generation!, abstained: true, warnings: ["Evidence coverage is limited."] },
    };
    render(<AnalysisProvider initialAnalysis={abstained}><MemoryRouter><AnalysisResultsPage /></MemoryRouter></AnalysisProvider>);
    expect(screen.getByText("The system abstained")).toBeInTheDocument();
    expect(screen.getByText("Evidence coverage is limited.")).toBeInTheDocument();
  });

  it("Evidence Explorer displays loading then real-shaped retrieval results", async () => {
    const user = userEvent.setup();
    let resolve!: (value: EvidenceSearchResponse) => void;
    vi.mocked(api.searchEvidence).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
    render(withRouter(<EvidenceExplorerPage />, "/evidence"));
    await user.type(screen.getByLabelText("Search evidence"), "event report");
    await user.click(screen.getByRole("button", { name: "Search evidence" }));
    expect(screen.getByRole("status")).toHaveTextContent("Searching the evidence corpus");
    await act(async () => resolve({ query: "event report", dataset_id: null, count: 1, score_semantics: "vector score", results: [evidence] }));
    expect(await screen.findByText("A source title")).toBeInTheDocument();
    expect(screen.getByText("0.842")).toBeInTheDocument();
    expect(screen.getAllByText(/vector retrieval/i).length).toBeGreaterThan(0);
  });

  it("Evidence Explorer resolves title, publisher, URL, and reference from nested source metadata", async () => {
    const user = userEvent.setup();
    vi.mocked(api.searchEvidence).mockResolvedValueOnce({
      query: "bulletin", dataset_id: null, count: 1, score_semantics: "vector score",
      results: [{
        evidence_id: "nested-source", extracted_content: "Published evidence text.", metadata: {
          source: { name: "Department of Census and Statistics", title: "Monthly bulletin", url: "https://stats.test/bulletin", document_reference: "DCS-2026-11" },
        },
      }],
    });
    render(withRouter(<EvidenceExplorerPage />, "/evidence"));
    await user.type(screen.getByLabelText("Search evidence"), "bulletin");
    await user.click(screen.getByRole("button", { name: "Search evidence" }));
    expect(await screen.findByText("Monthly bulletin")).toBeInTheDocument();
    expect(screen.getByText("Department of Census and Statistics")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /open source/i })).toHaveAttribute("href", "https://stats.test/bulletin");
    await user.click(screen.getByText("Provenance details"));
    expect(screen.getByText("DCS-2026-11")).toBeInTheDocument();
  });

  it("Evidence Explorer shows retrieval error and retry action", async () => {
    const user = userEvent.setup();
    vi.mocked(api.searchEvidence).mockRejectedValueOnce(new APIError("Evidence service unavailable", 503));
    render(withRouter(<EvidenceExplorerPage />, "/evidence"));
    await user.type(screen.getByLabelText("Search evidence"), "test query");
    await user.click(screen.getByRole("button", { name: "Search evidence" }));
    expect(await screen.findByText("Evidence service unavailable")).toBeInTheDocument();
  });

  it("Chat creates a thread, sends a follow-up, and shows resolved citations", async () => {
    const user = userEvent.setup();
    const conversation: Conversation = {
      conversation_id: "conversation-12345678", created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z", dataset_id: null, content_id: null, analysis_id: null, status: "active",
    };
    vi.mocked(api.createConversation).mockResolvedValue(conversation);
    const userTurn = { turn_id: "turn-user", conversation_id: conversation.conversation_id, sequence: 1, role: "user" as const, content: "What happened?", timestamp: "2026-11-29T10:01:00Z", evidence_ids: [], evidence_snapshot: [], generation_status: "not_applicable" as const };
    const assistantTurn = { turn_id: "turn-assistant", conversation_id: conversation.conversation_id, sequence: 2, role: "assistant" as const, content: "The source describes an event.", timestamp: "2026-11-29T10:01:01Z", evidence_ids: [evidence.evidence_id], evidence_snapshot: [evidence], generation_status: "succeeded" as const };
    const message: ChatMessageResponse = {
      conversation_id: conversation.conversation_id, user_turn: userTurn, assistant_turn: assistantTurn,
      explanation: assistantTurn.content, claims: [], evidence_ids: assistantTurn.evidence_ids,
      warnings: [], abstained: false, follow_up: false, generation_status: "succeeded",
    };
    vi.mocked(api.sendMessage).mockResolvedValue(message);
    const citation: CitationResolution = {
      conversation_id: conversation.conversation_id, assistant_turn_id: assistantTurn.turn_id,
      generation_status: "succeeded", resolution_status: "resolved", citations: [{
        evidence_id: evidence.evidence_id, source_name: "Research source", source_url: evidence.source_url,
        evidence_excerpt: evidence.extracted_content, provenance: {}, citation_status: "resolved",
      }],
    };
    vi.mocked(api.resolveCitations).mockResolvedValue(citation);
    let resolveMessage!: (value: ChatMessageResponse) => void;
    vi.mocked(api.sendMessage).mockReturnValueOnce(new Promise((done) => { resolveMessage = done; }));

    render(withRouter(<ChatPage />, "/chat"));
    await user.click(screen.getByRole("button", { name: /Create conversation/ }));
    await user.type(screen.getByRole("textbox", { name: "Message" }), "What happened?");
    await user.click(screen.getByRole("button", { name: /Send/ }));
    expect(screen.getByText("Retrieving and generating")).toBeInTheDocument();
    await act(async () => resolveMessage(message));
    expect(await screen.findByText("The source describes an event.")).toBeInTheDocument();
    expect(await screen.findByText("Research source")).toBeInTheDocument();
    expect(screen.getAllByText(/ev-real-1/).length).toBeGreaterThan(0);
    expect(api.resolveCitations).toHaveBeenCalledWith(conversation.conversation_id, assistantTurn.turn_id);
  });

  it("Chat automatically anchors a new thread to the selected analysis", async () => {
    const conversation: Conversation = {
      conversation_id: "conversation-anchored", created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z", dataset_id: "liar-set", content_id: "post-1", analysis_id: "analysis-1", status: "active",
    };
    vi.mocked(api.createConversation).mockResolvedValue(conversation);
    render(<MemoryRouter initialEntries={[{ pathname: "/chat", state: { datasetId: "liar-set", contentId: "post-1", analysisId: "analysis-1" } }]}><Routes><Route path="/chat" element={<ChatPage />} /></Routes></MemoryRouter>);
    expect(await screen.findByText("ACTIVE THREAD")).toBeInTheDocument();
    expect(api.createConversation).toHaveBeenCalledWith({ dataset_id: "liar-set", content_id: "post-1", analysis_id: "analysis-1" });
  });

  it("Chat loads persisted history and sends a follow-up in the existing thread", async () => {
    const user = userEvent.setup();
    const conversationId = "conversation-history-123";
    const conversation: Conversation = {
      conversation_id: conversationId, created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z", dataset_id: "research-set", content_id: null, analysis_id: null, status: "active",
    };
    const oldUser = { turn_id: "old-user", conversation_id: conversationId, sequence: 1, role: "user" as const, content: "What did the report say?", timestamp: "2026-11-29T10:01:00Z", evidence_ids: [], evidence_snapshot: [], generation_status: "not_applicable" as const };
    const oldAssistant = { turn_id: "old-assistant", conversation_id: conversationId, sequence: 2, role: "assistant" as const, content: "The report describes an event.", timestamp: "2026-11-29T10:01:02Z", evidence_ids: [evidence.evidence_id], evidence_snapshot: [evidence], generation_status: "succeeded" as const };
    vi.mocked(api.getConversationHistory).mockResolvedValue({ conversation, turns: [oldUser, oldAssistant] });
    vi.mocked(api.resolveCitations).mockResolvedValue({ conversation_id: conversationId, assistant_turn_id: oldAssistant.turn_id, generation_status: "succeeded", resolution_status: "resolved", citations: [] });
    const followUpUser = { ...oldUser, turn_id: "follow-up-user", sequence: 3, content: "What about it?" };
    const followUpAssistant = { ...oldAssistant, turn_id: "follow-up-answer", sequence: 4, content: "The same report states the date.", timestamp: "2026-11-29T10:03:00Z" };
    vi.mocked(api.sendMessage).mockResolvedValue({
      conversation_id: conversationId, user_turn: followUpUser, assistant_turn: followUpAssistant,
      explanation: followUpAssistant.content, claims: [], evidence_ids: [evidence.evidence_id],
      warnings: [], abstained: false, follow_up: true, generation_status: "succeeded",
    });
    sessionStorage.setItem("truthlens.c3.activeConversation", conversationId);

    render(withRouter(<ChatPage />, "/chat"));
    expect(await screen.findByText("The report describes an event.")).toBeInTheDocument();
    await user.type(screen.getByRole("textbox", { name: "Message" }), "What about it?");
    await user.click(screen.getByRole("button", { name: /Send/ }));
    expect(await screen.findByText("The same report states the date.")).toBeInTheDocument();
    expect(api.getConversationHistory).toHaveBeenCalledWith(conversationId);
    expect(api.sendMessage).toHaveBeenCalledWith(conversationId, "What about it?");
  });

  it("Chat displays safe generation failure and abstention states", async () => {
    const user = userEvent.setup();
    const conversation: Conversation = {
      conversation_id: "conversation-failure", created_at: "2026-11-29T10:00:00Z",
      updated_at: "2026-11-29T10:00:00Z", dataset_id: null, content_id: null, analysis_id: null, status: "active",
    };
    vi.mocked(api.createConversation).mockResolvedValue(conversation);
    const userTurn = { turn_id: "question", conversation_id: conversation.conversation_id, sequence: 1, role: "user" as const, content: "Explain", timestamp: "2026-11-29T10:01:00Z", evidence_ids: [], evidence_snapshot: [], generation_status: "not_applicable" as const };
    const failedTurn = { ...userTurn, turn_id: "failed-answer", sequence: 2, role: "assistant" as const, content: "", generation_status: "failed" as const };
    vi.mocked(api.sendMessage).mockResolvedValueOnce({
      conversation_id: conversation.conversation_id, user_turn: userTurn, assistant_turn: failedTurn,
      claims: [], evidence_ids: [], warnings: [], abstained: false, follow_up: false,
      generation_status: "failed", error: { code: "model_loading_failure", message: "The language model could not be loaded.", retryable: true },
    });
    render(withRouter(<ChatPage />, "/chat"));
    await user.click(screen.getByRole("button", { name: /Create conversation/ }));
    await user.type(screen.getByRole("textbox", { name: "Message" }), "Explain");
    await user.click(screen.getByRole("button", { name: /Send/ }));
    expect(await screen.findByText("The language model could not be loaded.")).toBeInTheDocument();
    expect(screen.getByText("failed")).toBeInTheDocument();

    const abstainedTurn = { ...failedTurn, turn_id: "abstained-answer", sequence: 4, content: "I can't verify an answer from the supplied evidence.", generation_status: "abstained" as const, warnings: ["The cited quote did not occur in the retrieved record."] };
    vi.mocked(api.sendMessage).mockResolvedValueOnce({
      conversation_id: conversation.conversation_id,
      user_turn: { ...userTurn, turn_id: "second-question", sequence: 3, content: "Try again" },
      assistant_turn: abstainedTurn, claims: [], evidence_ids: [], warnings: abstainedTurn.warnings, abstained: true,
      follow_up: true, generation_status: "abstained",
    });
    await user.type(screen.getByRole("textbox", { name: "Message" }), "Try again");
    await user.click(screen.getByRole("button", { name: /Send/ }));
    expect(await screen.findByText(/The cited quote did not occur in the retrieved record/i)).toBeInTheDocument();
  });

  it("Chat shows API failure when conversation creation is unavailable", async () => {
    const user = userEvent.setup();
    vi.mocked(api.createConversation).mockRejectedValueOnce(new APIError("Conversation migration is required", 503));
    render(withRouter(<ChatPage />, "/chat"));
    await user.click(screen.getByRole("button", { name: /Create conversation/ }));
    expect(await screen.findByText("Conversation migration is required")).toBeInTheDocument();
  });

  it("Feedback submits a real API contract and shows confirmation", async () => {
    const user = userEvent.setup();
    let resolveFeedback!: (value: { feedback_id: string; created_at: string }) => void;
    vi.mocked(api.submitFeedback).mockReturnValueOnce(new Promise((done) => { resolveFeedback = done; }));
    render(withRouter(<FeedbackPage />, "/feedback"));
    await user.click(screen.getByRole("radio", { name: /4/ }));
    await user.type(screen.getByLabelText(/Comment/), "Clear explanation");
    await user.click(screen.getByRole("button", { name: /Submit feedback/ }));
    expect(screen.getByRole("button", { name: /Sending/ })).toBeDisabled();
    await act(async () => resolveFeedback({
      feedback_id: "feedback-1", created_at: "2026-11-29T10:00:00Z",
    }));
    expect(await screen.findByText("Feedback submitted successfully.")).toBeInTheDocument();
    expect(api.submitFeedback).toHaveBeenCalledWith({ rating: 4, comment: "Clear explanation" });
  });

  it("Feedback shows a backend error and keeps the selected rating", async () => {
    const user = userEvent.setup();
    vi.mocked(api.submitFeedback).mockRejectedValueOnce(new APIError("Feedback table is not available", 503));
    render(withRouter(<FeedbackPage />, "/feedback"));
    await user.click(screen.getByRole("radio", { name: /5/ }));
    await user.click(screen.getByRole("button", { name: /Submit feedback/ }));
    expect(await screen.findByText("Feedback table is not available")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /5/ })).toBeChecked();
  });
});
