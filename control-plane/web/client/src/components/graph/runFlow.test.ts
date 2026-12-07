import { describe, expect, it } from "vitest";
import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import { buildTrace, criticalPath, searchCalls } from "@/components/runDetail/traceModel";
import { buildCallGraph } from "./callGraphModel";
import {
  MODES,
  failurePath,
  firstFailure,
  flowElements,
  graphMode,
  keysForCalls,
  parseOpen,
  serializeOpen,
  stepForKey,
  stepFrom,
} from "./runFlow";

const T0 = Date.parse("2026-11-10T23:00:35Z");
const iso = (ms: number) => new Date(T0 + ms).toISOString();
function call(id: string, parent: string | undefined, depth: number, at: number, dur: number, reasoner: string, agent: string, status = "succeeded"): WorkflowDAGLightweightNode {
  return { execution_id: id, parent_execution_id: parent, agent_node_id: agent, reasoner_id: reasoner, status, started_at: iso(at), completed_at: iso(at + dur), duration_ms: dur, workflow_depth: depth };
}

/** process_invoice: three calls. */
const invoice = [
  call("r", undefined, 0, 0, 266, "process_invoice", "intake"),
  call("s", "r", 1, 10, 17, "screen_vendor", "compliance"),
  call("p", "r", 1, 40, 29, "submit_invoice", "accounts-payable"),
];

/** triage_backlog shape: 12 triage calls, 4 failing, then a summary that ends last. */
function triage(): WorkflowDAGLightweightNode[] {
  const out = [call("r", undefined, 0, 0, 9_000, "triage_backlog", "intake")];
  for (let i = 0; i < 12; i++) out.push(call(`t${i}`, "r", 1, i * 10, 300, "triage_ticket", "support", i % 3 === 0 ? "failed" : "succeeded"));
  out.push(call("sum", "r", 1, 5_000, 3_000, "summarise", "reports"));
  out.push(call("send", "sum", 2, 7_000, 900, "send", "notifier"));
  return out;
}

describe("graph modes", () => {
  it("picks the mode from the call count", () => {
    expect([graphMode(3), graphMode(10), graphMode(11), graphMode(150), graphMode(151), graphMode(696)]).toEqual(["tiny", "tiny", "medium", "medium", "large", "large"]);
    expect(MODES.large.minimap && MODES.large.cull).toBe(true);
    expect(MODES.tiny.minimap || MODES.medium.minimap).toBe(false);
  });

  it("draws a tiny run top to bottom with every call and a duration on each edge", () => {
    const model = buildTrace(invoice)!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1, groupMin: MODES.tiny.groupMin });
    const { nodes, edges } = flowElements(g, { mode: "tiny", openedFrom: new Map() });
    expect(nodes.map((n) => n.data.kind)).toEqual(["call", "call", "call"]);
    const root = nodes.find((n) => n.id === "r")!;
    const kid = nodes.find((n) => n.id === "s")!;
    expect(kid.position.y).toBeGreaterThan(root.position.y);
    expect(edges.map((e) => (e.data as { duration?: number }).duration)).toEqual([17, 29]);
  });

  it("folds repeated siblings into a group card with its status mix and a sparkline", () => {
    const model = buildTrace(triage())!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1, groupMin: MODES.medium.groupMin });
    const { nodes, edges } = flowElements(g, { mode: "medium", openedFrom: new Map() });
    const group = nodes.find((n) => n.data.kind === "group")!;
    expect(group.data).toMatchObject({ count: 12, ok: 8, failed: 4, title: "Triage ticket", alert: "4 failed" });
    expect((group.data as { spark: number[] }).spark).toHaveLength(12);
    const into = edges.find((e) => e.target === group.id)!;
    expect(into.data).toMatchObject({ label: "×12", tone: "bad" });
    const root = nodes.find((n) => n.id === "r")!;
    expect(group.position.x).toBeGreaterThan(root.position.x);
  });
});

describe("clever defaults", () => {
  it("maps the run page's critical path onto graph cards", () => {
    const model = buildTrace(triage())!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1 });
    const keys = keysForCalls(g, criticalPath(model));
    expect(keys.has("sum") && keys.has("send") && keys.has("r")).toBe(true);
  });

  it("dims everything off the critical path, and off a selection's lineage", () => {
    const model = buildTrace(triage())!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1 });
    const crit = keysForCalls(g, ["r", "sum", "send"]);
    const a = flowElements(g, { mode: "medium", critical: crit, openedFrom: new Map() });
    const dimmed = a.nodes.filter((n) => n.data.isDimmed).map((n) => n.data.kind);
    expect(dimmed).toEqual(["group"]);
    const b = flowElements(g, { mode: "medium", selectedKey: "send", openedFrom: new Map() });
    expect(b.nodes.filter((n) => !n.data.isDimmed).map((n) => n.id).sort()).toEqual(["r", "send", "sum"]);
  });

  it("marks the failure path and the failure to look at first", () => {
    const model = buildTrace(triage())!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1 });
    expect(failurePath(g).size).toBe(2);
    expect(firstFailure(g)?.reasoner).toBe("triage_ticket");
  });

  it("dims what the toolbar search does not match", () => {
    const model = buildTrace(triage())!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1 });
    const match = keysForCalls(g, searchCalls(model, "notifier") ?? []);
    const { nodes } = flowElements(g, { mode: "medium", match, openedFrom: new Map() });
    expect(nodes.filter((n) => !n.data.isDimmed).map((n) => n.id)).toEqual(["send"]);
  });

  it("walks edges with the arrow keys in the layout's direction", () => {
    const model = buildTrace(triage())!;
    const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1 });
    expect(stepForKey("LR", "ArrowRight")).toBe("child");
    expect(stepForKey("TB", "ArrowRight")).toBe("next");
    const first = stepFrom(g, "r", "child")!;
    expect(stepFrom(g, first, "parent")).toBe("r");
    expect(stepFrom(g, first, "next")).toBe("sum");
    expect(stepFrom(g, first, "prev")).toBeUndefined();
  });

  it("packs an opened group into one grid beside its parent and keeps its siblings inked", () => {
    const model = buildTrace(triage())!;
    const key = "r/support\u241ftriage_ticket";
    const g = buildCallGraph(model, new Set([key]), { colW: 1, rowH: 1, groupMin: MODES.medium.groupMin });
    const openedFrom = new Map<string, string>();
    for (const n of g.nodes) if (n.parent && (n.more ? n.key.replace(/#more$/, "") : `${n.parent.key}/${n.agent}\u241f${n.reasoner}`) === key) openedFrom.set(n.key, key);
    expect(openedFrom.size).toBeGreaterThanOrEqual(12);
    const { nodes } = flowElements(g, { mode: "medium", openedFrom, selectedKey: "t0" });
    const block = nodes.find((n) => n.type === "block")!;
    expect((block.data as { calls: number }).calls).toBe(12);
    // The grid is wider than one card: the opened calls no longer stack in a column.
    const xs = new Set(nodes.filter((n) => openedFrom.has(n.id)).map((n) => n.position.x));
    expect(xs.size).toBeGreaterThan(1);
    // The summary branch stays a card outside the block.
    expect(nodes.find((n) => n.id === "sum")!.type).toBe("card");
    const dimmed = nodes.filter((n) => openedFrom.has(n.id) && n.data.isDimmed);
    expect(dimmed).toHaveLength(0);
  });

  it("keeps opened groups in one URL parameter", () => {
    const open = new Set(["r/a␟b", "r/c␟d"]);
    expect(parseOpen(serializeOpen(open))).toEqual(open);
    expect(parseOpen(null).size).toBe(0);
  });
});
