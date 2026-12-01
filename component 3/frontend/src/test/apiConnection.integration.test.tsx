import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { API_BASE_URL, api } from "../api/client";
import { DashboardPage } from "../pages/DashboardPage";

const runLiveAPITests = process.env.TRUTHLENS_RUN_API_INTEGRATION === "1";

describe("live FastAPI connection", () => {
  it.skipIf(!runLiveAPITests)("loads a real health response and displays the connection state", async () => {
    const health = await api.health();
    expect(health.status).toBe("ok");
    expect(health.service).toBe("truthlens-c3-api");

    render(<MemoryRouter><DashboardPage /></MemoryRouter>);
    expect(await screen.findByText("Connected")).toBeInTheDocument();
    expect(API_BASE_URL).toMatch(/^https?:\/\//);
  });
});
