import { describe, expect, it } from "vitest";
import { byImpact, curlFor, levelQuery, logLevel, rpmText, showFilter, type ListNode } from "@/pages/agentNodes/nodeModel";
import { healthOf } from "@/utils/nodeHealth";
import type { AgentNodeSummary } from "@/types/agentfield";

const n = (id: string, key: Parameters<typeof healthOf>[0], runs = 0, failed = 0): ListNode => ({
  node: { id } as AgentNodeSummary,
  health: healthOf(key),
  load: runs ? { node: id, runs, failed, timed_out: 0, reasoners: 1, cells: [] } : undefined,
});

describe("agent node model", () => {
  it("ranks not ready first (worst state first), then failures, then volume", () => {
    const list = [n("a", "ready", 100), n("b", "ready", 10, 2), n("c", "waiting"), n("d", "offline"), n("e", "ready")];
    expect(list.sort(byImpact).map((x) => x.node.id)).toEqual(["d", "c", "b", "a", "e"]);
  });

  it("filters failing, not ready and idle", () => {
    const list = [n("a", "ready", 100), n("b", "ready", 10, 2), n("c", "waiting")];
    expect(list.filter(showFilter("failing")).map((x) => x.node.id)).toEqual(["b"]);
    expect(list.filter(showFilter("down")).map((x) => x.node.id)).toEqual(["c"]);
    expect(list.filter(showFilter("idle")).map((x) => x.node.id)).toEqual(["c"]);
  });

  it("reads rpm at every scale", () => {
    expect(rpmText(0, 60)).toBe("0");
    expect(rpmText(1, 1440)).toBe("<0.01");
    expect(rpmText(30, 1440)).toBe("0.02");
    expect(rpmText(2880, 1440)).toBe("2.0");
    expect(rpmText(28_800, 1440)).toBe("20");
  });

  it("normalises levels and asks the server for their spellings", () => {
    expect(logLevel("WARNING")).toBe("warn");
    expect(logLevel("critical")).toBe("error");
    expect(logLevel("trace")).toBe("debug");
    expect(logLevel("notice")).toBe("info");
    expect(levelQuery("warn")).toEqual(["warn", "warning"]);
    expect(levelQuery("all")).toBeUndefined();
  });

  it("builds a curl against the execute endpoint with a placeholder key", () => {
    const c = curlFor("https://cp.example", "intake", "process_invoice");
    expect(c).toContain("https://cp.example/api/v1/execute/intake.process_invoice");
    expect(c).toContain("YOUR_API_KEY");
  });
});
