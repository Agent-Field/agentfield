import { describe, expect, it } from "vitest";
import { buildFleetGraph, failShare, upstreamOf, type FleetEdgeIn, type FleetNodeIn } from "./fleetGraphModel";

const spec = { colW: 300, rowH: 80 };
const node = (id: string, runs = 0, calls = 10): FleetNodeIn => ({ node: id, runs, calls, failed: 0, p95_ms: 0 });
const edge = (caller: string, callee: string, calls: number, failed = 0): FleetEdgeIn => ({ caller, callee, calls, failed, p50_ms: 10, p95_ms: 40 });

describe("buildFleetGraph", () => {
  it("puts entry nodes left and each node one column right of its deepest caller", () => {
    const g = buildFleetGraph(
      [node("intake", 50), node("compliance"), node("accounts-payable"), node("notifier")],
      [edge("intake", "compliance", 300), edge("intake", "accounts-payable", 250), edge("accounts-payable", "notifier", 40), edge("compliance", "notifier", 5)],
      spec,
    );
    const depth = Object.fromEntries(g.nodes.map((n) => [n.node, n.depth]));
    expect(depth).toEqual({ intake: 0, compliance: 1, "accounts-payable": 1, notifier: 2 });
    expect(g.byId.get("notifier")!.x).toBe(600);
    expect(g.maxCalls).toBe(300);
    expect(g.edges.every((e) => !e.back)).toBe(true);
  });

  it("cuts a cycle into one back edge and still lays every node out", () => {
    const g = buildFleetGraph([node("a", 5), node("b"), node("c")], [edge("a", "b", 10), edge("b", "c", 10), edge("c", "b", 2)], spec);
    expect(g.edges.filter((e) => e.back).map((e) => `${e.caller}>${e.callee}`)).toEqual(["c>b"]);
    expect(g.byId.get("c")!.depth).toBe(2);
  });

  it("gives registered nodes with no calls a card in the first column", () => {
    const g = buildFleetGraph([node("intake", 3)], [edge("intake", "compliance", 3)], spec, ["intake", "payments"]);
    expect(g.byId.get("payments")!.depth).toBe(0);
    expect(g.byId.get("payments")!.row).toBeGreaterThan(g.byId.get("intake")!.row);
  });

  it("orders a column by its callers so edges do not cross", () => {
    const g = buildFleetGraph(
      [node("a", 9), node("b", 8), node("x"), node("y")],
      [edge("a", "y", 10), edge("b", "x", 10)],
      spec,
    );
    const a = g.byId.get("a")!;
    const b = g.byId.get("b")!;
    const x = g.byId.get("x")!;
    const y = g.byId.get("y")!;
    expect(Math.sign(a.row - b.row)).toBe(Math.sign(y.row - x.row));
  });

  it("finds what breaks upstream when a node goes down", () => {
    const g = buildFleetGraph([node("intake", 5), node("billing", 2)], [edge("intake", "compliance", 9), edge("billing", "compliance", 3), edge("compliance", "notifier", 4)], spec);
    expect([...upstreamOf(g, "notifier")].sort()).toEqual(["billing", "compliance", "intake"]);
    expect([...upstreamOf(g, "intake")]).toEqual([]);
  });
});

describe("failShare", () => {
  it("says a failure share in words a row can hold", () => {
    expect(failShare(0, 100)).toBe("");
    expect(failShare(1, 5000)).toBe("<0.1%");
    expect(failShare(3, 100)).toBe("3.0%");
    expect(failShare(25, 100)).toBe("25%");
  });
});
