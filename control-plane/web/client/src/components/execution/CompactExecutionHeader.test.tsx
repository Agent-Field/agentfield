import React from "react";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import type { WorkflowExecution } from "../../types/executions";
import { CompactExecutionHeader } from "./CompactExecutionHeader";

vi.mock("../ui/notification", () => ({
  useErrorNotification: () => vi.fn(),
  useSuccessNotification: () => vi.fn(),
}));

vi.mock("../ui/tooltip", () => ({
  Tooltip: ({ children }: React.PropsWithChildren) => <>{children}</>,
  TooltipTrigger: ({ children }: React.PropsWithChildren) => <>{children}</>,
  TooltipContent: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

function makeExecution(
  overrides: Partial<WorkflowExecution> = {},
): WorkflowExecution {
  return {
    id: 1,
    workflow_id: "wf-1",
    execution_id: "exec-1",
    agentfield_request_id: "req-1",
    agent_node_id: "agent-1",
    workflow_depth: 0,
    reasoner_id: "do_task",
    status: "waiting",
    started_at: "2026-01-01T00:00:00Z",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  } as WorkflowExecution;
}

describe("CompactExecutionHeader", () => {
  it("renders Awaiting Agent Approval badge linked to /access when waiting_for_agent_approval", () => {
    render(
      <MemoryRouter>
        <CompactExecutionHeader
          execution={makeExecution({
            status: "waiting",
            status_reason: "waiting_for_agent_approval",
          })}
          activeTab="overview"
          onTabChange={vi.fn()}
          navigationTabs={[]}
        />
      </MemoryRouter>,
    );

    const badgeLink = screen.getByRole("link", {
      name: /Awaiting Agent Approval/i,
    });
    expect(badgeLink).toHaveAttribute("href", "/access");
  });
});
