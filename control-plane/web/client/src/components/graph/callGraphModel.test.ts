import { describe, expect, it } from "vitest";
import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import { buildTrace } from "@/components/runDetail/traceModel";
import { GRAPH_OPEN_CAP, buildCallGraph, lineage, nodeForCall, type GraphNode } from "./callGraphModel";

const T0 = Date.parse("2026-11-09T14:25:27Z");
const iso = (ms: number) => new Date(T0 + ms).toISOString();
const spec = { colW: 260, rowH: 60 };

function call(id: string, parent: string | undefined, depth: number, at: number, dur: number, reasoner: string, agent: string, status = "succeeded"): WorkflowDAGLightweightNode {
  return { execution_id: id, parent_execution_id: parent, agent_node_id: agent, reasoner_id: reasoner, status, started_at: iso(at), completed_at: iso(at + dur), duration_ms: dur, workflow_depth: depth };
}

/** The shape of process_month_end: 12 vendor closes, each screening and submitting its invoices, then a report. */
function monthEnd(failEvery = 0): WorkflowDAGLightweightNode[] {
  const out = [call("root", undefined, 0, 0, 36_000, "process_month_end", "intake")];
  let n = 0;
  for (let v = 0; v < 12; v++) {
    const vid = `v${v}`;
    out.push(call(vid, "root", 1, v * 100, 12_000, "process_vendor_close", "intake"));
    for (let i = 0; i < 25; i++) {
      const bad = failEvery > 0 && ++n % failEvery === 0;
      out.push(call(`${vid}s${i}`, vid, 2, v * 100 + i, 200, "screen_invoice", "compliance", bad ? "failed" : "succeeded"));
      out.push(call(`${vid}p${i}`, vid, 2, v * 100 + i + 1, 150, "submit_invoice", "accounts-payable"));
    }
  }
  out.push(call("rep", "root", 1, 30_000, 27, "submit_close_report", "accounts-payable"));
  out.push(call("rep-send", "rep", 2, 30_010, 14, "send", "notifier"));
  return out;
}

/** The tree in depth-first order, the order a reader scans it. */
function dfs(n: GraphNode, out: GraphNode[] = []): GraphNode[] {
  out.push(n);
  for (const c of n.children) dfs(c, out);
  return out;
}

describe("buildCallGraph", () => {
  it("draws 615 calls as six nodes: repeated calls group, and calls under a group merge by signature", () => {
    const model = buildTrace(monthEnd())!;
    const g = buildCallGraph(model, new Set(), spec);
    expect(model.size).toBe(615);
    expect(dfs(g.root).map((n) => `${n.reasoner}×${n.count}`)).toEqual([
      "process_month_end×1",
      "process_vendor_close×12",
      "screen_invoice×300",
      "submit_invoice×300",
      "submit_close_report×1",
      "send×1",
    ]);
    expect(g.maxCount).toBe(300);
  });

  it("lays depth out left to right and centres a parent on its children", () => {
    const g = buildCallGraph(buildTrace(monthEnd())!, new Set(), spec);
    const [root, vendor, screen, submit] = dfs(g.root);
    expect([root.x, vendor.x, screen.x]).toEqual([0, 260, 520]);
    expect(vendor.y).toBe((screen.y + submit.y) / 2);
    expect(g.width).toBe(3 * 260);
  });

  it("carries failures up the path so the route to them can be marked", () => {
    const g = buildCallGraph(buildTrace(monthEnd(10))!, new Set(), spec);
    const screen = g.nodes.find((n) => n.reasoner === "screen_invoice")!;
    expect(screen.failed).toBe(30);
    expect(screen.parent!.failedBelow).toBe(30);
    expect(g.root.failedBelow).toBe(30);
    expect(g.nodes.find((n) => n.reasoner === "submit_invoice")!.failedBelow).toBe(0);
  });

  it("opens a group into its calls, capped, with the rest in one +N node", () => {
    const model = buildTrace(monthEnd())!;
    const closed = buildCallGraph(model, new Set(), spec);
    const vendorKey = closed.root.children[0].key;
    const open = buildCallGraph(model, new Set([vendorKey]), spec);
    const vendors = open.root.children.filter((n) => n.reasoner === "process_vendor_close");
    expect(vendors).toHaveLength(12);
    expect(vendors[0].children.map((n) => `${n.reasoner}×${n.count}`)).toEqual(["screen_invoice×25", "submit_invoice×25"]);

    const screenKey = vendors[0].children[0].key;
    const deeper = buildCallGraph(model, new Set([vendorKey, screenKey]), spec);
    const v0 = deeper.root.children[0];
    expect(v0.children.filter((n) => n.reasoner === "screen_invoice" && !n.more)).toHaveLength(Math.min(25, GRAPH_OPEN_CAP));
    expect(v0.children.find((n) => n.more)?.count).toBe(25 - GRAPH_OPEN_CAP);
  });

  it("finds the node drawing a call and keeps its lineage inked", () => {
    const g = buildCallGraph(buildTrace(monthEnd())!, new Set(), spec);
    const n = nodeForCall(g, "v3s7")!;
    expect(n.reasoner).toBe("screen_invoice");
    const keep = lineage(n);
    expect(keep.has(g.root.key)).toBe(true);
    expect(keep.has(g.root.children[0].key)).toBe(true);
    expect(keep.has(g.nodes.find((x) => x.reasoner === "submit_close_report")!.key)).toBe(false);
  });

  it("keeps a 3-call run as three plain nodes", () => {
    const tl = [
      call("r", undefined, 0, 0, 500, "process_invoice", "intake"),
      call("a", "r", 1, 10, 100, "screen_invoice", "compliance"),
      call("b", "r", 1, 200, 120, "submit_invoice", "accounts-payable"),
    ];
    const g = buildCallGraph(buildTrace(tl)!, new Set(), spec);
    expect(dfs(g.root).map((n) => [n.reasoner, n.count, n.group])).toEqual([
      ["process_invoice", 1, false],
      ["screen_invoice", 1, false],
      ["submit_invoice", 1, false],
    ]);
  });
});
