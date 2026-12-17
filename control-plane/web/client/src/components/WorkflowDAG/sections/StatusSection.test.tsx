import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { StatusSection } from "./StatusSection";

const baseNode = {
  workflow_id: "wf-1",
  execution_id: "exec-1",
  agent_node_id: "agent-alpha",
  reasoner_id: "summarize",
  status: "waiting",
  started_at: "2026-01-01T00:00:00Z",
  workflow_depth: 0,
};

describe("StatusSection waiting reasons", () => {
  it("renders agent tag approval waiting copy from details.status_reason", () => {
    render(
      <StatusSection
        node={baseNode}
        details={{ status_reason: "waiting_for_agent_approval" }}
      />,
    );
    expect(screen.getByText("Awaiting Agent Approval")).toBeInTheDocument();
    expect(
      screen.getByText(
        "Execution is held until the target agent's tags are approved",
      ),
    ).toBeInTheDocument();
  });

  it("falls back to node.status_reason when details.status_reason is absent", () => {
    render(
      <StatusSection
        node={{ ...baseNode, status_reason: "awaiting_child" }}
      />,
    );
    expect(screen.getByText("Waiting on Child")).toBeInTheDocument();
    expect(
      screen.getByText("Execution is waiting for a child call to resume"),
    ).toBeInTheDocument();
  });

  it("renders default awaiting input copy when no status_reason is provided", () => {
    render(<StatusSection node={baseNode} />);
    expect(screen.getByText("Awaiting Input")).toBeInTheDocument();
    expect(
      screen.getByText("Execution is paused waiting for human input"),
    ).toBeInTheDocument();
  });
});
