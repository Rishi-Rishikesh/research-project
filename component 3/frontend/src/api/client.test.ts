import { afterEach, describe, expect, it, vi } from "vitest";
import { api, APIError } from "./client";

afterEach(() => vi.unstubAllGlobals());

describe("API service layer", () => {
  it("preserves genuine analysis and XAI data for the matching post", async () => {
    const payload = {
      analysis_id: "analysis-1", content_id: "post-1", dataset_id: "dataset-1",
      ground_truth_label: "FAKE", submitted_source_url: null,
      explanation: "The supplied evidence supports this limited finding.", evidence: [],
      prediction: "Fake", credibility_score: 0.81,
      xai_outputs: { method: "SHAP", feature_importance: [{ feature: "headline", value: 0.72 }] },
      grounded_generation: null, abstained: false, warnings: [],
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true, status: 200, json: async () => payload,
    } as Response));

    await expect(api.analyze({
      content: "A post", dataset_id: "dataset-1", content_id: "post-1",
    })).resolves.toMatchObject({
      content_id: "post-1", dataset_id: "dataset-1", xai_outputs: payload.xai_outputs,
    });
  });

  it("rejects malformed analysis payloads and post or dataset association mismatches", async () => {
    const base = {
      analysis_id: "analysis-1", content_id: "post-1", dataset_id: "dataset-1",
      explanation: "A response", evidence: [], prediction: null, ground_truth_label: null,
      credibility_score: null, xai_outputs: null, grounded_generation: null,
      abstained: false, warnings: [],
    };
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    fetchMock.mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({ ...base, xai_outputs: [] }) } as Response);
    await expect(api.analyze({ content: "A post", content_id: "post-1", dataset_id: "dataset-1" }))
      .rejects.toMatchObject<Partial<APIError>>({ message: "The API returned an invalid analysis response." });

    fetchMock.mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({ ...base, content_id: "other-post" }) } as Response);
    await expect(api.analyze({ content: "A post", content_id: "post-1", dataset_id: "dataset-1" }))
      .rejects.toMatchObject<Partial<APIError>>({ message: "The analysis response belongs to a different post." });

    fetchMock.mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({ ...base, dataset_id: "other-dataset" }) } as Response);
    await expect(api.analyze({ content: "A post", content_id: "post-1", dataset_id: "dataset-1" }))
      .rejects.toMatchObject<Partial<APIError>>({ message: "The analysis response belongs to a different dataset." });
  });

  it("calls the configured health endpoint and returns the real contract shape", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ status: "ok", service: "truthlens-c3-api", api_version: "1" }),
    } as Response);
    vi.stubGlobal("fetch", fetchMock);

    const response = await api.health();

    expect(response.service).toBe("truthlens-c3-api");
    expect(fetchMock).toHaveBeenCalledWith(expect.stringMatching(/\/health$/), expect.any(Object));
  });

  it("retains the persisted failed assistant response returned with HTTP 502", async () => {
    const failed = {
      conversation_id: "conv-1",
      user_turn: { turn_id: "user-1" },
      assistant_turn: { turn_id: "assistant-1", generation_status: "failed" },
      claims: [], evidence_ids: [], warnings: [], abstained: false,
      generation_status: "failed",
      error: { code: "provider_unavailable", message: "Provider unavailable", retryable: true },
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: false, status: 502, json: async () => failed,
    } as Response));

    await expect(api.sendMessage("conv-1", "Follow up")).resolves.toMatchObject({
      generation_status: "failed",
      assistant_turn: { turn_id: "assistant-1" },
    });
  });

  it("normalizes HTTP validation errors without losing the status", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: false,
      status: 422,
      json: async () => ({ detail: [{ msg: "content must not be blank" }] }),
    } as Response));

    await expect(api.health()).rejects.toMatchObject<Partial<APIError>>({
      status: 422,
      message: "content must not be blank",
    });
  });
});
