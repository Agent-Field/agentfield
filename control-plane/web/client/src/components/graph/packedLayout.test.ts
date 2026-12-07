import { describe, expect, it } from "vitest";
import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import { buildTrace } from "@/components/runDetail/traceModel";
import { buildCallGraph } from "./callGraphModel";
import { ASPECT, packLayout, type PackSpec } from "./packedLayout";

const T0 = Date.parse("2026-11-09T14:25:27Z");
const iso = (ms: number) => new Date(T0 + ms).toISOString();
function call(id: string, parent: string | undefined, at: number, reasoner: string, agent: string): WorkflowDAGLightweightNode {
  return { execution_id: id, parent_execution_id: parent, agent_node_id: agent, reasoner_id: reasoner, status: "succeeded", started_at: iso(at), completed_at: iso(at + 100), duration_ms: 100, workflow_depth: 0 };
}

/** process_month_end drawn with every call: 12 vendors, each fanning out to 50 leaf calls. */
function monthEnd() {
  const out = [call("root", undefined, 0, "process_month_end", "intake")];
  for (let v = 0; v < 12; v++) {
    out.push(call(`v${v}`, "root", v * 100, "process_vendor_close", "intake"));
    for (let i = 0; i < 50; i++) out.push(call(`v${v}c${i}`, `v${v}`, v * 100 + i, i % 2 ? "submit_invoice" : "screen_invoice", "compliance"));
  }
  return out;
}

const spec: PackSpec = { cardW: 248, cardH: () => 60, depthGap: 96, gap: 24, colGap: 64, cellGapX: 16, cellGapY: 12, pad: 12, labelH: 24 };

describe("packLayout", () => {
  const model = buildTrace(monthEnd())!;
  const g = buildCallGraph(model, new Set(), { colW: 1, rowH: 1, groupMin: Infinity });
  const p = packLayout(g, spec);

  it("puts every call somewhere and packs each fan-out of leaves into one block", () => {
    expect(p.pos.size).toBe(g.nodes.length);
    expect(p.blocks).toHaveLength(12);
    expect(p.blocks[0].keys).toHaveLength(50);
    expect(p.inBlock.get("v0c7")).toBe("v0#block");
  });

  it("lands near the pane's shape instead of a 600-card strip", () => {
    const aspect = p.width / p.height;
    expect(aspect).toBeGreaterThan(ASPECT / 2.5);
    expect(aspect).toBeLessThan(ASPECT * 2.5);
    expect(p.height).toBeLessThan(612 * 72 / 8);
  });

  it("keeps cards from overlapping", () => {
    const boxes = [...p.pos.entries()].map(([, v]) => v);
    const seen = new Set<string>();
    for (const b of boxes) {
      const k = `${Math.round(b.x)}:${Math.round(b.y)}`;
      expect(seen.has(k)).toBe(false);
      seen.add(k);
    }
    // Inside a block, cards sit on a grid at least one card apart.
    const inV0 = p.blocks[0].keys.map((k) => p.pos.get(k)!);
    for (let i = 1; i < inV0.length; i++) {
      const a = inV0[i - 1];
      const b = inV0[i];
      expect(Math.abs(a.x - b.x) >= spec.cardW || Math.abs(a.y - b.y) >= 60).toBe(true);
    }
  });

  it("keeps the tree reading left to right: a parent sits left of its children", () => {
    const root = p.pos.get("root")!;
    const v0 = p.pos.get("v0")!;
    expect(v0.x).toBeGreaterThan(root.x);
    expect(p.pos.get("v0c0")!.x).toBeGreaterThan(v0.x);
  });
});
