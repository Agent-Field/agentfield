import { describe, expect, it } from "vitest";
import { nodeHealth } from "@/utils/nodeHealth";
import { formatRate } from "@/utils/numberFormat";
import type { AgentNodeSummary } from "@/types/agentfield";

const NOW = Date.parse("2026-12-05T01:00:00Z");

function node(p: Partial<AgentNodeSummary>): AgentNodeSummary {
  return {
    id: "n",
    base_url: "http://n:8000",
    version: "1.0.0",
    team_id: "default",
    health_status: "active",
    lifecycle_status: "ready",
    reasoner_count: 1,
    skill_count: 0,
    deployment_type: "long_running",
    ...p,
  } as AgentNodeSummary;
}

const ago = (ms: number) => new Date(NOW - ms).toISOString();

describe("nodeHealth", () => {
  it("calls a node that still sends heartbeats but fails its health check Unreachable, not Offline", () => {
    const h = nodeHealth(node({ health_status: "inactive", lifecycle_status: "offline", last_heartbeat: ago(2_000) }), NOW);
    expect(h.key).toBe("unreachable");
  });

  it("calls a node whose heartbeats stopped Offline", () => {
    expect(nodeHealth(node({ health_status: "inactive", lifecycle_status: "offline", last_heartbeat: ago(5 * 60_000) }), NOW).key).toBe("offline");
    expect(nodeHealth(node({ health_status: "inactive", lifecycle_status: "offline", last_heartbeat: undefined }), NOW).key).toBe("offline");
  });

  it("never calls a serverless node Unreachable from a heartbeat it does not send", () => {
    const h = nodeHealth(node({ deployment_type: "serverless", health_status: "inactive", lifecycle_status: "offline", last_heartbeat: ago(1_000) }), NOW);
    expect(h.key).toBe("offline");
  });

  it("keeps approval, degraded, starting and ready apart", () => {
    expect(nodeHealth(node({ lifecycle_status: "pending_approval" as AgentNodeSummary["lifecycle_status"], health_status: "unknown" }), NOW).key).toBe("waiting");
    expect(nodeHealth(node({ lifecycle_status: "degraded" }), NOW).key).toBe("degraded");
    expect(nodeHealth(node({ lifecycle_status: "starting" }), NOW).key).toBe("starting");
    expect(nodeHealth(node({ last_heartbeat: ago(1_000) }), NOW).key).toBe("ready");
  });
});

describe("formatters", () => {
  it("keeps a decimal only where it matters", () => {
    expect(formatRate(1)).toBe("100%");
    expect(formatRate(0.995)).toBe("99.5%");
    expect(formatRate(0.42)).toBe("42%");
    expect(formatRate(null)).toBe("—");
  });
});
