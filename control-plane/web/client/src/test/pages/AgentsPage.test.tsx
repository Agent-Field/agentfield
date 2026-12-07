import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AgentsPage } from "@/pages/AgentsPage";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import type { AgentNodeSummary } from "@/types/agentfield";
import type { NodeLoad } from "@/services/nodeProfileApi";

const pageState = vi.hoisted(() => ({
  navigate: vi.fn<(to: string | number) => void>(),
  nodes: [] as AgentNodeSummary[],
  tags: [] as AgentTagSummary[],
  isLoading: false,
  isError: false,
  error: null as Error | null,
  load: undefined as NodeLoad | undefined,
  params: new URLSearchParams(),
}));

vi.mock("react-router", () => ({
  Link: ({ children, to, ...props }: React.PropsWithChildren<{ to: string } & React.AnchorHTMLAttributes<HTMLAnchorElement>>) => (
    <a href={to} {...props}>
      {children}
    </a>
  ),
  useNavigate: () => pageState.navigate,
  useSearchParams: () => {
    const [, force] = React.useReducer((x: number) => x + 1, 0);
    const set = (next: URLSearchParams | ((prev: URLSearchParams) => URLSearchParams)) => {
      pageState.params = new URLSearchParams(typeof next === "function" ? next(pageState.params) : next);
      force();
    };
    return [pageState.params, set];
  },
}));

vi.mock("@/hooks/queries", () => ({
  useAgents: () => ({
    data: pageState.isError ? undefined : { nodes: pageState.nodes },
    isLoading: pageState.isLoading,
    isError: pageState.isError,
    error: pageState.error,
  }),
  useAgentTagSummaries: () => ({ data: pageState.tags }),
}));

vi.mock("@tanstack/react-query", () => {
  const idle = { data: undefined, isLoading: false, isError: false, isSuccess: false, error: null, refetch: vi.fn() };
  return {
    keepPreviousData: undefined,
    useQuery: ({ queryKey }: { queryKey: unknown[] }) => {
      if (queryKey[0] === "node-load") return { ...idle, isSuccess: true, data: pageState.load };
      if (queryKey[0] === "node-details") return { ...idle, isSuccess: true, data: { reasoners: [{ id: "triage" }], skills: [], base_url: "http://alpha:8000" } };
      if (queryKey[0] === "node-did") return { ...idle, isSuccess: true, data: { did: "did:key:z7QHzvw5dsQcxo5ow7H5XXBUeL75W0za" } };
      return idle;
    },
    useInfiniteQuery: () => ({ ...idle, data: undefined }),
  };
});

vi.mock("@/services/api", () => ({ getNodeDetails: vi.fn(), fetchNodeLogsText: vi.fn(), parseNodeLogsNDJSON: vi.fn(), NodeLogsError: class extends Error {} }));
vi.mock("@/services/configurationApi", () => ({ startAgent: vi.fn() }));
vi.mock("@/components/ui/notification", () => ({ useErrorNotification: () => vi.fn() }));

const now = Date.now();

function node(id: string, extra: Partial<AgentNodeSummary>): AgentNodeSummary {
  return {
    id,
    version: "1.0.0",
    team_id: "team-a",
    deployment_type: "long_running",
    reasoner_count: 2,
    skill_count: 1,
    base_url: `http://${id}:8000`,
    health_status: "active",
    lifecycle_status: "ready",
    last_heartbeat: new Date(now - 2_000).toISOString(),
    ...extra,
  } as AgentNodeSummary;
}

function fleet(): AgentNodeSummary[] {
  return [
    node("busy", {}),
    node("quiet", {}),
    node("flaky", {}),
    node("payments", { lifecycle_status: "pending_approval" as AgentNodeSummary["lifecycle_status"], health_status: "unknown" as AgentNodeSummary["health_status"] }),
  ];
}

function load(): NodeLoad {
  const cells = Array.from({ length: 24 }, () => ({ runs: 10, failed: 0 }));
  return {
    window: "24h",
    from: new Date(now - 86_400_000).toISOString(),
    to: new Date(now).toISOString(),
    latency: "rollup",
    bucket_seconds: 3600,
    registered: { busy: new Date(now - 26 * 86_400_000).toISOString() },
    nodes: [
      { node: "busy", runs: 2880, failed: 0, timed_out: 0, reasoners: 2, cells, p95_ms: 1400 },
      { node: "flaky", runs: 100, failed: 3, timed_out: 1, reasoners: 1, cells, p95_ms: 21_000 },
    ],
  };
}

function rowNames(): string[] {
  return screen
    .getAllByRole("row")
    .slice(1)
    .map((r) => within(r).getAllByRole("link")[0].textContent ?? "");
}

describe("AgentsPage", () => {
  beforeEach(() => {
    pageState.navigate.mockReset();
    pageState.nodes = [];
    pageState.tags = [];
    pageState.isLoading = false;
    pageState.isError = false;
    pageState.error = null;
    pageState.load = undefined;
    pageState.params = new URLSearchParams();
  });
  afterEach(() => vi.clearAllMocks());

  it("says loading, error and empty plainly", () => {
    pageState.isLoading = true;
    const a = render(<AgentsPage />);
    expect(screen.getByText("Loading agent nodes")).toBeInTheDocument();
    a.unmount();

    pageState.isLoading = false;
    pageState.isError = true;
    pageState.error = new Error("request failed");
    const b = render(<AgentsPage />);
    expect(screen.getByText("Couldn't load agent nodes")).toBeInTheDocument();
    b.unmount();

    pageState.isError = false;
    render(<AgentsPage />);
    expect(screen.getByText("No agent nodes yet")).toBeInTheDocument();
  });

  it("puts not-ready then failing nodes first, one row each, with rpm, errors, p95 and a link to the page", () => {
    pageState.nodes = fleet();
    pageState.load = load();
    render(<AgentsPage />);
    expect(rowNames()).toEqual(["payments", "flaky", "busy", "quiet"]);
    const busy = screen.getAllByRole("row")[3];
    expect(within(busy).getByRole("link").getAttribute("href")).toBe("/agents?node=busy&window=24h");
    expect(busy.textContent).toContain("2.0"); // 2880 runs over 24 h = 2.0 rpm
    expect(busy.textContent).toContain("1.4s");
    expect(screen.getAllByRole("row")[2].textContent).toContain("4.0%"); // 4 of 100
    expect(screen.getByText("3 of 4 ready")).toBeInTheDocument();
  });

  it("filters from the bar and clears", () => {
    pageState.nodes = fleet();
    pageState.load = load();
    render(<AgentsPage />);
    fireEvent.click(screen.getByRole("button", { name: /^Failing/ }));
    expect(rowNames()).toEqual(["flaky"]);
    fireEvent.click(screen.getByRole("button", { name: /^Failing/ }));
    fireEvent.click(screen.getByRole("button", { name: /^Idle/ }));
    expect(rowNames()).toEqual(["payments", "quiet"]);
    fireEvent.click(screen.getByRole("button", { name: /^Idle/ }));
    fireEvent.change(screen.getByLabelText("Filter agent nodes"), { target: { value: "nothing" } });
    expect(screen.getByText("No nodes match")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(rowNames()).toHaveLength(4);
  });

  it("opens a preview on row click with a real way into the full page", () => {
    pageState.nodes = fleet();
    pageState.load = load();
    render(<AgentsPage />);
    fireEvent.click(screen.getAllByRole("row")[3]);
    expect(pageState.params.get("peek")).toBe("busy");
    const preview = screen.getByRole("complementary", { name: "Agent node busy" });
    expect(within(preview).getByRole("link", { name: /Open/ }).getAttribute("href")).toBe("/agents?node=busy&window=24h");
    fireEvent.click(within(preview).getByRole("button", { name: "Close preview" }));
    expect(pageState.params.get("peek")).toBeNull();
  });

  it("opens a node's page with copy buttons and its state, and goes back to the list", () => {
    pageState.nodes = fleet();
    pageState.load = load();
    pageState.params = new URLSearchParams("node=payments");
    render(<AgentsPage />);
    expect(screen.getByRole("heading", { level: 1, name: "payments" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy id" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy DID" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy URL" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy curl" })).toBeInTheDocument();
    expect(screen.getByText("takes no calls")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Review tags" }).getAttribute("href")).toBe("/access");
    fireEvent.click(screen.getByRole("button", { name: /Agent nodes/ }));
    expect(pageState.params.get("node")).toBeNull();
  });

  it("says when a linked node isn't registered", () => {
    pageState.nodes = fleet();
    pageState.params = new URLSearchParams("node=ghost");
    render(<AgentsPage />);
    expect(screen.getByText("not registered")).toBeInTheDocument();
  });
});
