import React from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { MemoryRouter } from "react-router";
import { HealthStrip } from "@/components/HealthStrip";

const renderStrip = () => render(<MemoryRouter><HealthStrip /></MemoryRouter>);

const state = vi.hoisted(() => ({
  llmHealth: vi.fn(),
  queueStatus: vi.fn(),
  agents: vi.fn(),
  sseSync: vi.fn(),
  refreshAllLiveQueries: vi.fn(),
}));

vi.mock("@/hooks/queries", () => ({
  useLLMHealth: () => state.llmHealth(),
  useQueueStatus: () => state.queueStatus(),
  useAgents: () => state.agents(),
}));

vi.mock("@/hooks/useSSEQuerySync", () => ({
  useSSESync: () => state.sseSync(),
}));

vi.mock("@/components/ui/button", () => ({
  Button: ({
    children,
    ...props
  }: React.PropsWithChildren<React.ButtonHTMLAttributes<HTMLButtonElement>>) => (
    <button type="button" {...props}>
      {children}
    </button>
  ),
}));

vi.mock("@/components/ui/badge", () => ({
  Badge: ({ children }: React.PropsWithChildren) => <span>{children}</span>,
}));

vi.mock("@/components/ui/separator", () => ({
  Separator: () => <hr />,
}));

vi.mock("@/components/ui/popover", () => ({
  Popover: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  PopoverTrigger: ({ children }: React.PropsWithChildren) => <>{children}</>,
  PopoverContent: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
}));

vi.mock("@/components/ui/tooltip", () => ({
  TooltipProvider: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  Tooltip: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  TooltipTrigger: ({ children }: React.PropsWithChildren) => <>{children}</>,
  TooltipContent: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
}));

function setup({
  llm = { enabled: true, healthy: true, endpoints: [{ name: "primary", healthy: true }] } as object | undefined,
  queue = { enabled: true, total_running: 3, agents: [] } as object | undefined,
  nodes = [{ health_status: "ready" }, { health_status: "active" }] as object[],
  connected = true,
  reconnecting = false,
} = {}) {
  state.refreshAllLiveQueries.mockReset();
  state.llmHealth.mockReturnValue({ isLoading: false, data: llm });
  state.queueStatus.mockReturnValue({ data: queue });
  state.agents.mockReturnValue({ data: { count: nodes.length, nodes } });
  state.sseSync.mockReturnValue({
    execConnected: connected,
    reconnecting,
    refreshAllLiveQueries: state.refreshAllLiveQueries,
  });
}

describe("HealthStrip", () => {
  beforeEach(() => setup());

  it("says how many agent nodes are ready and that updates are live", () => {
    renderStrip();
    expect(screen.getByRole("link", { name: "2 of 2 agent nodes ready" })).toBeInTheDocument();
    expect(screen.getByText("Live")).toBeInTheDocument();
    expect(screen.getByText("3 running")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Refresh data" })).toBeNull();
  });

  it("leaves out what this control plane does not have configured", () => {
    setup({ llm: { enabled: false, healthy: false, endpoints: [] }, queue: { enabled: false, total_running: 0, agents: [] } });
    renderStrip();
    expect(screen.queryByText(/LLM/)).toBeNull();
    expect(screen.queryByText(/running/)).toBeNull();
    expect(screen.queryByText(/Degraded/i)).toBeNull();
  });

  it("names an LLM endpoint that is down", () => {
    setup({ llm: { enabled: true, healthy: false, endpoints: [{ name: "primary", healthy: false }] } });
    renderStrip();
    expect(screen.getByText("LLM endpoint down")).toBeInTheDocument();
  });

  it("offers a refresh when live updates stop", async () => {
    setup({ connected: false });
    const user = userEvent.setup();
    renderStrip();
    expect(screen.getByText("Disconnected")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Refresh data" }));
    expect(state.refreshAllLiveQueries).toHaveBeenCalledTimes(1);
  });
});
