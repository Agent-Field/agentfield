import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import type { WorkflowExecution } from "../../types/executions";
import { ExecutionApprovalPanel } from "./ExecutionApprovalPanel";

function makeExecution(
  overrides: Partial<WorkflowExecution> = {},
): WorkflowExecution {
  return {
    id: 1,
    workflow_id: "wf-1",
    execution_id: "exec-1",
    agentfield_request_id: "req-1",
    agent_node_id: "agent-pending-1",
    workflow_depth: 0,
    reasoner_id: "run_task",
    status: "waiting",
    started_at: "2026-01-01T00:00:00Z",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  } as WorkflowExecution;
}

describe("ExecutionApprovalPanel", () => {
  it("renders the pending agent tag approval notice with link to /access", () => {
    render(
      <MemoryRouter>
        <ExecutionApprovalPanel
          execution={makeExecution({
            status_reason: "waiting_for_agent_approval",
          })}
        />
      </MemoryRouter>,
    );

    expect(screen.getByText("Awaiting Agent Approval")).toBeInTheDocument();
    expect(screen.getByText("agent-pending-1")).toBeInTheDocument();
    const link = screen.getByRole("link", {
      name: /Review pending agent tags in Access/i,
    });
    expect(link).toHaveAttribute("href", "/access");
  });

  it("renders empty state when there is no approval request and no agent approval wait reason", () => {
    render(
      <MemoryRouter>
        <ExecutionApprovalPanel execution={makeExecution()} />
      </MemoryRouter>,
    );

    expect(
      screen.getByText("No approval request for this execution."),
    ).toBeInTheDocument();
  });
});
