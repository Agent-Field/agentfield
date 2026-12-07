import { describe, expect, it } from "vitest";
import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import {
  buildAxis,
  formatTick,
  tickStep,
  buildTrace,
  criticalPath,
  defaultFolds,
  findCause,
  flattenRows,
  reveal,
  searchCalls,
  GAP_WIDTH,
  axisTicks,
  callVersion,
  formatAnchor,
  formatLogOffset,
  indexRefusals,
  refusalSummary,
  groupRefusals,
} from "./traceModel";
import { formatDuration } from "@/utils/duration";

const T0 = Date.parse("2026-11-09T15:43:40Z");
const iso = (ms: number) => new Date(T0 + ms).toISOString().replace(/\.\d{3}Z$/, "Z");

/** A call as the lightweight DAG sends it: second-precision times, exact duration_ms. */
function call(
  id: string,
  parent: string | undefined,
  depth: number,
  startMs: number,
  durationMs: number,
  status = "succeeded",
  reasoner = id,
  agent = "node-a",
): WorkflowDAGLightweightNode {
  return {
    execution_id: id,
    parent_execution_id: parent,
    agent_node_id: agent,
    reasoner_id: reasoner,
    status,
    started_at: iso(Math.floor(startMs / 1000) * 1000),
    completed_at: iso(Math.floor((startMs + durationMs) / 1000) * 1000),
    duration_ms: durationMs,
    workflow_depth: depth,
  };
}

/** The shape of run_20261109_154340_jy60nhkl: a batch that fans out 12 orders, then sits idle until it times out. */
function timedOutBatch(): WorkflowDAGLightweightNode[] {
  const out = [call("root", undefined, 0, 0, 695_395, "timeout", "run_batch", "order-orchestrator")];
  for (let i = 0; i < 12; i++) {
    out.push(call(`o${i}`, "root", 1, 0, 24_600 + i * 100, "succeeded", "process_order", "order-orchestrator"));
    for (const [j, r] of ["forecast_demand", "check_stock", "send"].entries()) {
      out.push(call(`o${i}-${j}`, `o${i}`, 2, 1000 * j, 265 + j, "succeeded", r, `svc-${j}`));
    }
  }
  return out;
}

describe("buildTrace", () => {
  it("takes a call's length from duration_ms, so sub-second calls are not 0ms", () => {
    const m = buildTrace(timedOutBatch())!;
    const n = m.byId.get("o0-0")!;
    expect(n.endMs - n.startMs).toBe(265);
    expect(formatDuration(n.endMs - n.startMs)).toBe("265ms");
  });

  it("groups repeated siblings with typical and slowest times", () => {
    const m = buildTrace(timedOutBatch())!;
    expect(m.root.groups).toHaveLength(1);
    const g = m.root.groups[0];
    expect(g.reasoner).toBe("process_order");
    expect(g.members).toHaveLength(12);
    expect(g.inside).toBe(36);
    expect(g.p50Ms).toBeGreaterThanOrEqual(24_600);
    expect(g.maxMs).toBe(24_600 + 11 * 100);
  });

  it("splits a call's time into its own and its children's", () => {
    const m = buildTrace(timedOutBatch())!;
    // The batch's children ran for ~25.7s; the rest of its 11m 35s was its own (idle) time.
    expect(m.root.selfMs).toBe(695_395 - (24_600 + 11 * 100));
  });
});

describe("findCause", () => {
  it("names a timeout's idle stretch after its last call", () => {
    const m = buildTrace(timedOutBatch())!;
    const c = findCause(m)!;
    expect(c.node.id).toBe("root");
    expect(c.idleMs).toBe(695_395 - 25_700);
    expect(c.lastChildEndOffsetMs).toBe(25_700);
  });

  it("goes to the deepest failing call on the earliest failing path, even under a root that succeeded", () => {
    const tl = [
      call("r", undefined, 0, 0, 14_000, "succeeded", "triage_backlog"),
      call("q1", "r", 1, 0, 12_000, "succeeded", "triage_queue"),
      call("t1", "q1", 2, 2000, 300, "succeeded", "triage_ticket"),
      call("t2", "q1", 2, 2100, 265, "failed", "triage_ticket"),
      call("t3", "q1", 2, 2200, 265, "failed", "triage_ticket"),
    ];
    const c = findCause(buildTrace(tl)!)!;
    expect(c.node.id).toBe("t2");
    expect(c.failing).toBe(2);
  });

  it("is null for a run that did not fail", () => {
    expect(findCause(buildTrace([call("r", undefined, 0, 0, 10)])!)).toBeNull();
  });
});

describe("rows", () => {
  it("opens groups while the run fits about a screen, and reveals a call inside a closed group", () => {
    const m = buildTrace(timedOutBatch())!;
    const f = defaultFolds(m);
    const rows = flattenRows(m, f);
    // Root, the open group, and its 12 members folded to one line each.
    expect(rows.map((r) => r.kind)).toEqual(["call", "group", ...Array(12).fill("call")]);
    const closed = { folded: new Set<string>(), openGroups: new Set<string>() };
    const shown = flattenRows(m, reveal(m, "o5-1", closed));
    expect(shown.some((r) => r.kind === "call" && r.node.id === "o5-1")).toBe(true);
  });

  it("a search shows every hit with its ancestors, ignoring folds", () => {
    const m = buildTrace(timedOutBatch())!;
    const hits = searchCalls(m, "check_stock svc-1")!;
    expect(hits.size).toBe(12);
    const rows = flattenRows(m, defaultFolds(m), hits);
    expect(rows.filter((r) => r.kind === "call" && hits.has(r.node.id))).toHaveLength(12);
  });
});

describe("buildAxis", () => {
  it("folds an idle stretch so busy time fills the plot", () => {
    const m = buildTrace(timedOutBatch())!;
    const a = buildAxis(m, true);
    expect(a.compressed).toBe(true);
    expect(a.segments.filter((s) => s.gap)).toHaveLength(1);
    // The 25.7 s of work takes everything but the gap's sliver.
    expect(a.x(T0 + 25_700)).toBeCloseTo(1 - GAP_WIDTH, 3);
    expect(a.t(a.x(T0 + 10_000))).toBeCloseTo(T0 + 10_000, 0);
  });

  it("stays linear when nothing is idle", () => {
    const m = buildTrace([call("r", undefined, 0, 0, 1000), call("c", "r", 1, 100, 800)])!;
    expect(buildAxis(m, true).compressed).toBe(false);
  });
});

describe("criticalPath", () => {
  it("follows the child that ended last, then the one before it", () => {
    const tl = [
      call("r", undefined, 0, 0, 10_000),
      call("a", "r", 1, 0, 3000),
      call("b", "r", 1, 1000, 1000),
      call("c", "r", 1, 3000, 7000),
    ];
    const cp = criticalPath(buildTrace(tl)!);
    expect([...cp].sort()).toEqual(["a", "c", "r"]);
  });
});

describe("scale", () => {
  it("builds, folds, flattens and finds the critical path of 10,001 calls quickly", () => {
    const tl: WorkflowDAGLightweightNode[] = [call("root", undefined, 0, 0, 600_000, "failed", "run")];
    for (let i = 0; i < 100; i++) {
      tl.push(call(`p${i}`, "root", 1, i * 100, 60_000, "succeeded", "batch"));
      for (let j = 0; j < 99; j++) tl.push(call(`p${i}-${j}`, `p${i}`, 2, i * 100 + j * 10, 250 + (j % 7) * 40, j === 5 && i === 3 ? "failed" : "succeeded", "item"));
    }
    const t0 = performance.now();
    const m = buildTrace(tl)!;
    const f = defaultFolds(m);
    const rows = flattenRows(m, reveal(m, "p3-5", f));
    criticalPath(m);
    buildAxis(m, true);
    findCause(m);
    const elapsed = performance.now() - t0;
    expect(m.size).toBe(10_001);
    expect(rows.length).toBeLessThan(400);
    expect(elapsed).toBeLessThan(1500);
  });
});

describe("axis tick labels", () => {
  it("keeps ticks a few ms apart distinct after a long idle stretch", () => {
    const step = tickStep(30, 6);
    expect(step).toBe(5);
    const labels = [20_000, 20_005, 20_010].map((t) => formatTick(t, step));
    expect(new Set(labels).size).toBe(3);
    expect(labels[1]).toBe("20.005s");
  });
  it("reads like formatOffset at coarse steps", () => {
    expect(formatTick(20_000, 5_000)).toBe("20s");
    expect(formatTick(250, 50)).toBe("250ms");
    expect(formatTick(1_500, 500)).toBe("1.5s");
  });
});

/** process_invoice on Nov 9: the run waits 20 s, then two 11-14 ms calls, then fails. */
function idleThenQuick(): WorkflowDAGLightweightNode[] {
  return [
    call("root", undefined, 0, 0, 20_100, "failed", "process_invoice", "intake"),
    call("a", "root", 1, 20_000, 11, "succeeded", "screen_vendor", "compliance"),
    call("b", "root", 1, 20_012, 14, "succeeded", "screen_vendor", "compliance"),
  ];
}

describe("axisTicks", () => {
  it("anchors the time after an idle break and counts the rest from it", () => {
    const m = buildTrace(idleThenQuick())!;
    const a = buildAxis(m, true);
    expect(a.segments.filter((s) => s.gap)).toHaveLength(1);
    const ticks = axisTicks(a, m.startMs, 0, 1);
    const anchor = ticks.find((t) => t.anchor)!;
    expect(anchor.label).toBe("20.0s");
    const after = ticks.filter((t) => !t.anchor && t.t > anchor.t).map((t) => t.label);
    expect(after.length).toBeGreaterThan(1);
    for (const l of after) expect(l).toMatch(/^\+\d+ms$/);
    expect(new Set(after).size).toBe(after.length);
    // The break keeps room for its label.
    const gap = a.segments.find((s) => s.gap)!;
    expect(gap.x1 - gap.x0).toBeCloseTo(GAP_WIDTH, 5);
  });

  it("counts from the run's start where nothing was hidden", () => {
    const m = buildTrace([call("r", undefined, 0, 0, 3000), call("c", "r", 1, 100, 2800)])!;
    const labels = axisTicks(buildAxis(m, true), m.startMs, 0, 1).map((t) => t.label);
    expect(labels[0]).toBe("0");
    expect(labels.every((l) => !l.startsWith("+"))).toBe(true);
  });

  it("keeps a run that ends in a break to the busy stretch's own labels", () => {
    const m = buildTrace(timedOutBatch())!;
    const ticks = axisTicks(buildAxis(m, true), m.startMs, 0, 1);
    // The run's end is in the Took column; an end label would sit on the break and the last tick.
    expect(ticks.some((t) => t.anchor)).toBe(false);
    expect(ticks.every((t) => t.f <= 1 - GAP_WIDTH + 1e-6)).toBe(true);
    expect(formatAnchor(20_000)).toBe("20.0s");
    expect(formatAnchor(677_000)).toBe("11m 17s");
    expect(formatAnchor(450)).toBe("450ms");
    expect(formatLogOffset(20_004)).toBe("20.004s");
    expect(formatLogOffset(677_240)).toBe("11m 17.2s");
    expect(formatLogOffset(-3)).toBe("0.000s");
  });
});

describe("refusals", () => {
  const decisions = [
    { id: 7, decided_at: new Date(T0 + 20_005).toISOString(), decision: "pending_approval", reason_code: "agent_pending_approval", target_agent_id: "payments", target_function: "pay_vendor", execution_id: "a" },
    { id: 8, decided_at: new Date(T0 + 20_006).toISOString(), decision: "allow", target_agent_id: "notifier", execution_id: "a" },
    { id: 9, decided_at: new Date(T0 + 20_090).toISOString(), decision: "deny", reason_code: "access_denied", target_agent_id: "ledger", target_function: "post", execution_id: "elsewhere" },
  ];

  it("hangs each refused or held call under the call that made it, from structured fields", () => {
    const m = buildTrace(idleThenQuick())!;
    const idx = indexRefusals(m, decisions);
    expect(idx.get("a")!.map((r) => [r.kind, r.fn, r.why])).toEqual([["held", "pay_vendor", "Awaiting tag approval"]]);
    // A caller outside the run hangs under the root.
    expect(idx.get("root")!.map((r) => r.kind)).toEqual(["refused"]);
    const s = refusalSummary(idx, m);
    expect(s).toEqual({ count: 2, refused: 1, firstCallerId: "a" });

    const rows = flattenRows(m, defaultFolds(m), null, idx);
    const keys = rows.map((r) => (r.kind === "refusal" ? `x:${r.refusal.fn}` : r.key));
    expect(keys).toEqual(["root", "a", "x:pay_vendor", "b", "x:post"]);
    const held = rows[2];
    expect(held.kind === "refusal" && held.depth).toBe(2);
  });

  it("folds identical blocks under one caller into one row that opens to each", () => {
    const m = buildTrace(idleThenQuick())!;
    const held = (id: number, ms: number) => ({
      id,
      decided_at: new Date(T0 + ms).toISOString(),
      decision: "pending_approval",
      reason_code: "agent_pending_approval",
      target_agent_id: "payments",
      target_function: "refund",
      execution_id: "a",
    });
    const idx = indexRefusals(m, [held(1, 20_001), held(2, 20_002), held(3, 20_003), { ...held(4, 20_004), target_function: "charge" }]);
    expect(groupRefusals(idx.get("a")!).map((g) => [g.members[0].fn, g.members.length])).toEqual([["refund", 3], ["charge", 1]]);

    const folds = defaultFolds(m);
    let rows = flattenRows(m, folds, null, idx).filter((r) => r.kind === "refusal");
    expect(rows.map((r) => (r.kind === "refusal" ? `${r.refusal.fn}×${r.members.length}` : ""))).toEqual(["refund×3", "charge×1"]);
    const group = rows[0];
    const open = { ...folds, openGroups: new Set([...folds.openGroups, group.key]) };
    rows = flattenRows(m, open, null, idx).filter((r) => r.kind === "refusal");
    expect(rows.map((r) => (r.kind === "refusal" ? `${r.refusal.id}${r.inGroup ? "·" : ""}` : ""))).toEqual(["1", "1·", "2·", "3·", "4"]);
  });
});

describe("callVersion", () => {
  it("shows the serving version when the DAG has one, nothing when it is unknown", () => {
    const c = call("a", undefined, 0, 0, 10);
    expect(callVersion({ ...c, agent_version: "1.2.0" })).toBe("v1.2.0");
    expect(callVersion({ ...c, agent_version: "canary" })).toBe("canary");
    expect(callVersion({ ...c, agent_version: null })).toBeNull();
    expect(callVersion(c)).toBeNull();
  });
});
