import { render, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { DeveloperOverview } from "@/pages/dashboard/DeveloperOverview";
import { groupTrend } from "@/pages/dashboard/devDashboard";
import { foldCells } from "@/pages/dashboard/EndpointTable";
import type { DevDashboard, FailureGroups } from "@/services/dashboardService";

const state = vi.hoisted(() => ({
  nodes: [] as object[],
  dash: vi.fn(),
  failures: vi.fn(),
}));

vi.mock("@/hooks/queries", () => ({
  useAgents: () => ({ data: { nodes: state.nodes, count: state.nodes.length }, isLoading: false }),
  useLLMHealth: () => ({ data: { enabled: false, healthy: false, endpoints: [] } }),
  useQueueStatus: () => ({ data: { enabled: false, total_running: 0, agents: [] } }),
}));

vi.mock("@/services/dashboardService", () => ({
  getTriggerMetrics: () => Promise.resolve({ events_24h: 0, dlq_depth: 0 }),
  getDeveloperDashboard: (...a: unknown[]) => state.dash(...a),
  getFailureGroups: (...a: unknown[]) => state.failures(...a),
}));

const NOW = Date.now();
const HOUR = 3_600_000;

function dashboard(over: Partial<DevDashboard> = {}): DevDashboard {
  const to = new Date(Math.ceil(NOW / HOUR) * HOUR);
  const from = new Date(to.getTime() - 24 * HOUR);
  const series = Array.from({ length: 24 }, (_, i) => ({
    start: new Date(from.getTime() + i * HOUR).toISOString(),
    runs: i < 4 ? 80 : 0,
    failed: i === 2 ? 3 : 0,
    p50_ms: i < 4 ? 120 : undefined,
    p95_ms: i < 4 ? 900 : undefined,
    p99_ms: i < 4 ? 4000 : undefined,
    in_flight: i < 4 ? 0.4 : undefined,
  }));
  return {
    generated_at: new Date(NOW).toISOString(),
    window: "24h",
    from: from.toISOString(),
    to: to.toISOString(),
    bucket_seconds: 3600,
    source: "rollup",
    exact: true,
    totals: { runs: 320, failed: 3, timed_out: 0, running: 0, reasoners: 1, last_run_at: series[3].start, p50_ms: 120, p95_ms: 900, p99_ms: 4000 },
    series,
    reasoners: [
      {
        agent: "intake",
        reasoner: "process_invoice",
        version: "1.0.0",
        runs: 320,
        failed: 3,
        timed_out: 0,
        last_run_at: series[3].start,
        cells: series.map((s) => ({ runs: s.runs, failed: s.failed, p95_ms: s.p95_ms })),
        p50_ms: 120,
        p95_ms: 900,
        p99_ms: 4000,
        sampled: 320,
      },
    ],
    stalls: [{ agent: "intake", reasoner: "process_invoice", last_run_at: series[3].start, usual_per_hour: 80, quiet_seconds: 20 * 3600 }],
    changes: [],
    tags: ["finance"],
    latency: "rollup",
    nodes: [{ id: "intake", version: "1.0.0", registered_at: from.toISOString() }],
    ...over,
  };
}

function failures(over: Partial<FailureGroups["groups"][number]> = {}): FailureGroups {
  return {
    from: "",
    to: "",
    total: 3,
    exact: true,
    groups: [
      {
        id: "abc123",
        cause: "Client error '401 Unauthorized' for url '…'",
        example: "Client error '401 Unauthorized' for url 'http://cp/api/v1/executions/exec_1'",
        count: 3,
        failed: 3,
        timed_out: 0,
        reasoners: [{ value: "process_invoice", count: 3 }],
        agents: [{ value: "intake", count: 3 }],
        first_seen: new Date(NOW - 10 * 24 * HOUR).toISOString(),
        last_seen: new Date(NOW - 20 * HOUR).toISOString(),
        last_24h: 0,
        prev_24h: 0,
        spark: [0, 3, 0],
        ...over,
      },
    ],
  };
}

function renderPage(path = "/dashboard") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <DeveloperOverview />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("DeveloperOverview", () => {
  beforeEach(() => {
    state.nodes = [
      { id: "intake", version: "1.0.0", health_status: "ready", lifecycle_status: "ready", last_heartbeat: new Date().toISOString() },
      { id: "payments", lifecycle_status: "pending_approval", last_heartbeat: new Date().toISOString() },
    ];
    state.dash.mockReset().mockResolvedValue(dashboard());
    state.failures.mockReset().mockResolvedValue(failures());
  });

  it("leads with a stopped reasoner and a node waiting for approval, as two chip lines", async () => {
    renderPage();
    expect(await screen.findByText("Runs stopped")).toBeTruthy();
    expect(screen.getAllByText("Needs approval").length).toBeGreaterThan(0);
    expect(document.body.textContent?.includes("usually 80/h")).toBe(true);
  });

  it("asks for the window from the URL, and auto without one", async () => {
    renderPage("/dashboard?window=30d&agent=intake");
    await screen.findByText("Runs stopped");
    expect(state.dash.mock.calls[0][0]).toMatchObject({ window: "30d", agents: ["intake"] });
    renderPage("/dashboard");
    expect(state.dash.mock.calls[state.dash.mock.calls.length - 1][0]).toMatchObject({ window: undefined });
  });

  it("draws the four golden signals with their window figures", async () => {
    renderPage();
    await screen.findByText("Throughput");
    for (const t of ["Error rate", "Latency", "In flight"]) expect(screen.getByText(t)).toBeTruthy();
    expect(document.body.textContent?.includes("0.94%")).toBe(true);
  });

  it("lists error groups by fingerprint with the reasoners hit", async () => {
    renderPage();
    expect(await screen.findByText("Client error '401 Unauthorized' for url '…'")).toBeTruthy();
    const link = screen.getByTitle("Client error '401 Unauthorized' for url 'http://cp/api/v1/executions/exec_1'");
    expect(link.getAttribute("href")?.includes("cause=abc123")).toBe(true);
  });

  it("says all clear when nothing needs anyone", async () => {
    state.nodes = [{ id: "intake", lifecycle_status: "ready", health_status: "ready", last_heartbeat: new Date().toISOString() }];
    state.dash.mockResolvedValue(dashboard({ stalls: [] }));
    renderPage();
    expect(await screen.findByText("All clear")).toBeTruthy();
  });
});

describe("dashboard rules", () => {
  it("a group is new when first seen in the last day, rising when the day doubled", () => {
    const now = Date.now();
    expect(groupTrend({ first_seen: new Date(now - HOUR).toISOString(), last_24h: 2, prev_24h: 0 }, now)).toBe("new");
    expect(groupTrend({ first_seen: new Date(now - 5 * 24 * HOUR).toISOString(), last_24h: 20, prev_24h: 5 }, now)).toBe("rising");
    expect(groupTrend({ first_seen: new Date(now - 5 * 24 * HOUR).toISOString(), last_24h: 6, prev_24h: 1 }, now)).toBe(null);
    expect(groupTrend({ first_seen: new Date(now - HOUR).toISOString(), last_24h: 0, prev_24h: 0 }, now)).toBe(null);
  });

  it("folds cells into at most 30 slices, adding counts and keeping the worst p95", () => {
    const cells = Array.from({ length: 120 }, (_, i) => ({ runs: 1, failed: i % 4 === 0 ? 1 : 0, p95_ms: i }));
    const f = foldCells(cells);
    expect(f.length).toBe(30);
    expect(f[0]).toEqual({ runs: 4, failed: 1, p95: 3 });
  });
});
