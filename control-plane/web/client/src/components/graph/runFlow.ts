import type { Edge, Node } from "@xyflow/react";
import type { FlowCardData } from "@/components/WorkflowDAG/FlowCard";
import { BAD, LIVE, type CallNode } from "@/components/runDetail/traceModel";
import { CARD_H, CARD_W, formatMs as fmt, humanize } from "@/components/WorkflowDAG/FlowCard";
import { GRAPH_GROUP_MIN, lineage, nodeForCall, type CallGraph, type GraphNode } from "./callGraphModel";
import { packLayout } from "./packedLayout";

/*
 * What the run graph draws at each size. The mode follows the run's call count, never a setting:
 *
 *   tiny   (≤ TINY_MAX calls)    every call its own card, top to bottom like the run reads, a duration on each edge.
 *   medium (≤ MEDIUM_MAX calls)  left to right by depth, repeated siblings fold into ×N group cards.
 *   large  (above)               as medium, plus a minimap, off-screen culling, and the selection's lineage in focus.
 *
 * Everything here is pure: the React Flow host only renders what these return.
 */

export type GraphMode = "tiny" | "medium" | "large";
export const TINY_MAX = 10;
export const MEDIUM_MAX = 150;

export interface ModeSpec {
  /** TB draws depth downwards; LR draws depth to the right. */
  dir: "TB" | "LR";
  /** Distance between depths, then between siblings, in px. */
  depthGap: number;
  siblingGap: number;
  groupMin: number;
  minimap: boolean;
  /** Draw only what is on screen. */
  cull: boolean;
}

export const MODES: Record<GraphMode, ModeSpec> = {
  tiny: { dir: "TB", depthGap: 150, siblingGap: 300, groupMin: Infinity, minimap: false, cull: false },
  medium: { dir: "LR", depthGap: 340, siblingGap: 124, groupMin: GRAPH_GROUP_MIN, minimap: false, cull: false },
  large: { dir: "LR", depthGap: 340, siblingGap: 124, groupMin: GRAPH_GROUP_MIN, minimap: true, cull: true },
};

export function graphMode(calls: number): GraphMode {
  if (calls <= TINY_MAX) return "tiny";
  if (calls <= MEDIUM_MAX) return "medium";
  return "large";
}

/** Graph keys of the nodes that hold any of these calls. */
export function keysForCalls(graph: CallGraph, ids: Iterable<string>): Set<string> {
  const out = new Set<string>();
  for (const id of ids) {
    const n = nodeForCall(graph, id);
    if (n) out.add(n.key);
  }
  return out;
}

/** Every node on a path from the root to a failure: the nodes with a failure at or below them. */
export function failurePath(graph: CallGraph): Set<string> {
  const out = new Set<string>();
  for (const n of graph.nodes) if (n.failedBelow > 0) out.add(n.key);
  return out;
}

/** The deepest node on the failure path that fails itself, first by start: where to look first. */
export function firstFailure(graph: CallGraph): GraphNode | undefined {
  let best: GraphNode | undefined;
  for (const n of graph.nodes) {
    if (n.failed + n.timedOut === 0) continue;
    if (!best || n.depth > best.depth || (n.depth === best.depth && n.startMs < best.startMs)) best = n;
  }
  return best;
}

export type Step = "parent" | "child" | "prev" | "next";

/** The arrow keys walk edges: depth to the parent or first child, across to the previous or next sibling. */
export function stepFrom(graph: CallGraph, key: string, step: Step): string | undefined {
  const n = graph.byKey.get(key);
  if (!n) return undefined;
  if (step === "parent") return n.parent?.key;
  if (step === "child") return n.children[0]?.key;
  const sibs = n.parent?.children ?? [];
  const i = sibs.indexOf(n);
  return sibs[step === "prev" ? i - 1 : i + 1]?.key;
}

/** Which key the arrow means in this direction of layout. */
export function stepForKey(dir: ModeSpec["dir"], key: string): Step | undefined {
  const map: Record<string, Step> =
    dir === "LR"
      ? { ArrowLeft: "parent", ArrowRight: "child", ArrowUp: "prev", ArrowDown: "next" }
      : { ArrowUp: "parent", ArrowDown: "child", ArrowLeft: "prev", ArrowRight: "next" };
  return map[key];
}

/** Opened groups live in the URL as one `graph` parameter. */
export function parseOpen(param: string | null): Set<string> {
  if (!param) return new Set();
  return new Set(param.split("|").filter(Boolean));
}
export function serializeOpen(open: ReadonlySet<string>): string {
  return [...open].sort().join("|");
}

export const SPARK_BINS = 32;

function spark(calls: CallNode[]): number[] {
  const ds = [...calls].sort((a, b) => a.startMs - b.startMs).map((c) => Math.max(0, c.endMs - c.startMs));
  if (ds.length <= SPARK_BINS) return ds;
  const out: number[] = [];
  for (let b = 0; b < SPARK_BINS; b++) {
    const from = Math.floor((b * ds.length) / SPARK_BINS);
    const to = Math.floor(((b + 1) * ds.length) / SPARK_BINS);
    let m = 0;
    for (let i = from; i < to; i++) if (ds[i] > m) m = ds[i];
    out.push(m);
  }
  return out;
}

export function edgeWidth(count: number, max: number): number {
  return 1.75 + 4.25 * Math.sqrt(count / Math.max(1, max));
}

export interface FlowOptions {
  mode: GraphMode;
  /** The selected node's key; its lineage stays inked in medium and large. */
  selectedKey?: string;
  /** Keys to keep inked when the critical path is on. */
  critical?: Set<string> | null;
  /** Keys that match the toolbar's search, or whose agent node is in focus; the rest dim. */
  match?: Set<string> | null;
  /** Groups whose calls are drawn one by one (they keep a card to fold them again). */
  openedFrom: Map<string, string>;
  /** Pack wide fan-outs into grid blocks and wrap long sibling lists (see packedLayout.ts). */
  packed?: boolean;
}

/** `graph` must come from buildCallGraph with colW = rowH = 1. */
export function flowElements(graph: CallGraph, o: FlowOptions): { nodes: Node[]; edges: Edge[] } {
  const spec = MODES[o.mode];
  // Build the graph with colW = rowH = 1: then a node's y is its row, and depth its column.
  // Every call, or a big graph: pack all fan-outs. Otherwise, pack only a group the reader opened, so its
  // calls land as one grid beside their parent instead of a column, and the rest keeps its tree.
  const packOpened = !o.packed && spec.dir === "LR" && o.openedFrom.size > 0;
  const packed =
    (o.packed || packOpened) && spec.dir === "LR"
      ? packLayout(graph, {
          blockable: packOpened ? (n) => o.openedFrom.has(n.key) : undefined,
          cardW: CARD_W,
          cardH: (n) => (n.count === 1 && !n.more ? CARD_H.call : CARD_H.group),
          depthGap: 96,
          gap: 20,
          colGap: 72,
          cellGapX: 16,
          cellGapY: 12,
          pad: 14,
          labelH: 26,
        })
      : null;
  const pos = (n: GraphNode) =>
    packed
      ? packed.pos.get(n.key)!
      : spec.dir === "LR"
        ? { x: n.depth * spec.depthGap, y: n.y * spec.siblingGap }
        : { x: n.y * spec.siblingGap, y: n.depth * spec.depthGap };

  let keep: Set<string> | null = null;
  const selected = o.selectedKey ? graph.byKey.get(o.selectedKey) : undefined;
  if (selected && o.mode !== "tiny") {
    keep = lineage(selected);
    // A call in an opened group keeps its siblings from that group inked: the reader opened them to see them.
    const from = o.openedFrom.get(selected.key);
    if (from) for (const [k, g] of o.openedFrom) if (g === from) keep.add(k);
  }
  else if (o.match) keep = o.match;
  else if (o.critical) keep = o.critical;

  const nodes: Node[] = graph.nodes.map((n) => {
    const single = n.count === 1 && !n.more;
    const c = n.calls[0];
    const bad = n.failed + n.timedOut;
    const data: FlowCardData = {
      kind: single ? "call" : n.more ? "more" : "group",
      key: n.key,
      agent: n.agent,
      title: n.more ? `${n.count} more` : humanize(n.reasoner),
      meta: single ? (LIVE.has(c.status) ? "running" : fmt(c.endMs - c.startMs)) : `p95 ${fmt(n.p95Ms)}`,
      status: single ? c.status : undefined,
      count: n.count,
      ok: n.count - bad - n.active,
      failed: n.failed,
      timedOut: n.timedOut,
      active: n.active,
      spark: single ? undefined : spark(n.calls),
      alert: !single && bad ? `${bad} failed` : undefined,
      isDimmed: keep ? !keep.has(n.key) : false,
      isFocusPrimary: !!o.critical?.has(n.key),
      dir: spec.dir,
      parentGroup: o.openedFrom.get(n.key),
    };
    return {
      id: n.key,
      type: "card",
      position: pos(n),
      // Sizes before measuring, so the minimap and culling see cards that are not on screen yet.
      initialWidth: CARD_W,
      initialHeight: single ? CARD_H.call : CARD_H.group,
      selected: n.key === o.selectedKey,
      data,
    };
  });

  const edges: Edge[] = [];
  for (const b of packed?.blocks ?? []) {
    const members = b.keys.map((k) => graph.byKey.get(k)!);
    const calls = members.reduce((a, m) => a + m.count, 0);
    const failed = members.reduce((a, m) => a + m.failedBelow, 0);
    const names = [...new Set(members.map((m) => humanize(m.reasoner)))];
    const dim = keep ? !keep.has(b.parentKey) : false;
    nodes.push({
      id: b.id,
      type: "block",
      position: { x: b.x, y: b.y },
      width: b.w,
      height: b.h,
      zIndex: -1,
      selectable: false,
      data: { calls, failed, names, isDimmed: dim, dir: spec.dir },
    });
    edges.push({
      id: `${b.parentKey}→${b.id}`,
      source: b.parentKey,
      target: b.id,
      type: "flow",
      data: {
        label: `×${calls}`,
        width: edgeWidth(calls, graph.maxCount),
        tone: failed > 0 ? "bad" : members.some((m) => m.active > 0) ? "live" : undefined,
        emphasis: dim ? "muted" : "default",
      },
    });
  }
  for (const n of graph.nodes) {
    if (!n.parent || packed?.inBlock.has(n.key)) continue;
    const single = n.count === 1 && !n.more;
    const c = n.calls[0];
    const dim = keep ? !(keep.has(n.key) && keep.has(n.parent.key)) : false;
    const crit = !!o.critical?.has(n.key) && !!o.critical?.has(n.parent.key);
    const showDuration = o.mode === "tiny" && single && !LIVE.has(c.status);
    edges.push({
      id: `${n.parent.key}→${n.key}`,
      source: n.parent.key,
      target: n.key,
      type: "flow",
      data: {
        label: single ? (showDuration ? fmt(c.endMs - c.startMs) : undefined) : `×${n.count}`,
        width: single ? undefined : edgeWidth(n.count, graph.maxCount),
        tone: n.failedBelow > 0 || (single && BAD.has(c.status)) ? "bad" : n.active > 0 ? "live" : undefined,
        emphasis: dim ? "muted" : crit ? "focus" : "default",
        duration: single ? c.endMs - c.startMs : undefined,
      },
    });
  }
  return { nodes, edges };
}
