import { describe, expect, it } from "vitest";
import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import { restartTargetId } from "./restartTarget";

const node = (execution_id: string, status: string, workflow_depth = 1) =>
  ({ execution_id, status, workflow_depth, agent_node_id: "a", reasoner_id: "r", started_at: "2026-01-01T00:00:00Z" }) as WorkflowDAGLightweightNode;

describe("restartTargetId", () => {
  it("restarts from the first failed step, not the root", () => {
    const timeline = [node("root", "failed", 0), node("ok", "succeeded"), node("bad", "failed")];
    expect(restartTargetId([node("root", "running", 0), node("ok", "succeeded"), node("bad", "failed"), node("late", "timeout")], "root")).toBe("bad");
    expect(restartTargetId(timeline, "root")).toBe("root");
  });

  it("treats timeout and cancelled as restart points", () => {
    expect(restartTargetId([node("root", "succeeded", 0), node("t", "timeout")], "root")).toBe("t");
    expect(restartTargetId([node("root", "succeeded", 0), node("c", "cancelled")], "root")).toBe("c");
  });

  it("falls back to the root when nothing failed or the graph is not loaded", () => {
    expect(restartTargetId([node("root", "succeeded", 0), node("ok", "succeeded")], "root")).toBe("root");
    expect(restartTargetId(undefined, "root")).toBe("root");
  });
});
