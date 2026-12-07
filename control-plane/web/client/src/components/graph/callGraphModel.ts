import { BAD, LIVE, type CallNode, type TraceModel } from "@/components/runDetail/traceModel";

/*
 * The run graph's model: the run's call tree with repeated calls grouped, laid out left to right by depth.
 *
 * Sibling calls to the same reasoner on the same agent node fold into one node at GRAPH_GROUP_MIN. The calls
 * under a group merge by the same signature, so 300 invoices that each call `screen_invoice` draw as one
 * `screen_invoice ×267` node, not 267. A 696-call run draws as 12 nodes. Opening a group shows its own calls,
 * the first GRAPH_OPEN_CAP of them plus one "+N more" node. Pure functions only, unit-tested.
 */

/** Siblings to one reasoner fold into a group at this many (the waterfall folds at the same count). */
export const GRAPH_GROUP_MIN = 3;
/** An opened group shows at most this many of its calls; the rest stay in one "+N more" node. */
export const GRAPH_OPEN_CAP = 24;

export interface GraphNode {
  /** Stable across refetches and expansion: the signature path from the root, or a call id. */
  key: string;
  agent: string;
  reasoner: string;
  /** The calls this node stands for: one for a plain call, many for a group. */
  calls: CallNode[];
  /** A plain call when 1. */
  count: number;
  failed: number;
  timedOut: number;
  active: number;
  /** Failed or timed-out calls in this node and everything drawn under it. */
  failedBelow: number;
  p50Ms: number;
  p95Ms: number;
  /** The node's earliest start, for ordering siblings. */
  startMs: number;
  parent: GraphNode | null;
  children: GraphNode[];
  depth: number;
  /** True for a group that can open (more than one call, not already open). */
  group: boolean;
  /** A "+N more" stand-in for calls an opened group does not draw; `calls` holds them. */
  more: boolean;
  x: number;
  y: number;
}

export interface CallGraph {
  root: GraphNode;
  nodes: GraphNode[];
  byKey: Map<string, GraphNode>;
  /** Layout extent in px. */
  width: number;
  height: number;
  /** The busiest edge's call count, for scaling stroke widths. */
  maxCount: number;
}

export interface GraphLayoutSpec {
  colW: number;
  rowH: number;
  /** Siblings fold at this many; Infinity draws every call (the tiny mode). Defaults to GRAPH_GROUP_MIN. */
  groupMin?: number;
}

const SEP = "␟";

function quantile(sorted: number[], p: number): number {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1))];
}

function makeNode(calls: CallNode[], parent: GraphNode | null, key: string, opts: { group: boolean; more: boolean }): GraphNode {
  const first = calls[0];
  const durs = calls.map((c) => Math.max(0, c.endMs - c.startMs)).sort((a, b) => a - b);
  let failed = 0;
  let timedOut = 0;
  let active = 0;
  let startMs = Infinity;
  for (const c of calls) {
    if (c.status === "timeout") timedOut++;
    else if (BAD.has(c.status)) failed++;
    if (LIVE.has(c.status)) active++;
    if (c.startMs < startMs) startMs = c.startMs;
  }
  return {
    key,
    agent: first.step.agent_node_id,
    reasoner: first.step.reasoner_id,
    calls,
    count: calls.length,
    failed,
    timedOut,
    active,
    failedBelow: 0,
    p50Ms: quantile(durs, 0.5),
    p95Ms: quantile(durs, 0.95),
    startMs,
    parent,
    children: [],
    depth: parent ? parent.depth + 1 : 0,
    group: opts.group,
    more: opts.more,
    x: 0,
    y: 0,
  };
}

/**
 * Builds the grouped tree. `open` holds the keys of groups the reader opened; a key that no longer exists
 * (a refetch changed the run) is ignored.
 */
export function buildCallGraph(model: TraceModel, open: ReadonlySet<string>, spec: GraphLayoutSpec): CallGraph {
  const groupMin = spec.groupMin ?? GRAPH_GROUP_MIN;
  const nodes: GraphNode[] = [];
  const byKey = new Map<string, GraphNode>();
  const add = (n: GraphNode) => {
    nodes.push(n);
    byKey.set(n.key, n);
    return n;
  };

  const grow = (n: GraphNode) => {
    if (n.more) return;
    const merged = n.count > 1;
    const kids: CallNode[] = [];
    for (const c of n.calls) for (const k of c.children) kids.push(k);
    kids.sort((a, b) => a.startMs - b.startMs || a.order - b.order);
    const buckets = new Map<string, CallNode[]>();
    for (const k of kids) {
      const sig = k.step.agent_node_id + SEP + k.step.reasoner_id;
      let b = buckets.get(sig);
      if (!b) buckets.set(sig, (b = []));
      b.push(k);
    }
    for (const [sig, calls] of buckets) {
      const key = `${n.key}/${sig}`;
      const grouped = calls.length >= groupMin || (merged && calls.length > 1);
      if (grouped && !open.has(key)) {
        n.children.push(add(makeNode(calls, n, key, { group: true, more: false })));
        continue;
      }
      // Plain calls, or an opened group: one node per call, capped.
      const shown = grouped ? calls.slice(0, GRAPH_OPEN_CAP) : calls;
      for (const c of shown) n.children.push(add(makeNode([c], n, c.id, { group: false, more: false })));
      const rest = calls.length - shown.length;
      if (rest > 0) n.children.push(add(makeNode(calls.slice(shown.length), n, `${key}#more`, { group: false, more: true })));
    }
    for (const c of n.children) grow(c);
  };

  const root = add(makeNode([model.root], null, model.root.id, { group: false, more: false }));
  grow(root);

  // Failures below, bottom-up (nodes are in pre-order, so walk backwards).
  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i];
    n.failedBelow += n.failed + n.timedOut;
    if (n.parent) n.parent.failedBelow += n.failedBelow;
  }

  // Dendrogram layout: leaves take rows in order; a parent sits at the middle of its first and last child.
  let row = 0;
  let maxDepth = 0;
  const place = (n: GraphNode) => {
    if (n.depth > maxDepth) maxDepth = n.depth;
    n.x = n.depth * spec.colW;
    if (!n.children.length) {
      n.y = row++ * spec.rowH;
      return;
    }
    for (const c of n.children) place(c);
    n.y = (n.children[0].y + n.children[n.children.length - 1].y) / 2;
  };
  place(root);

  let maxCount = 1;
  for (const n of nodes) if (n.parent && n.count > maxCount) maxCount = n.count;

  return { root, nodes, byKey, width: (maxDepth + 1) * spec.colW, height: Math.max(1, row) * spec.rowH, maxCount };
}

/** The graph node that draws a call: its own node, else the group or "+N more" holding it. */
export function nodeForCall(graph: CallGraph, callId: string): GraphNode | undefined {
  const own = graph.byKey.get(callId);
  if (own) return own;
  return graph.nodes.find((n) => n.count > 1 && n.calls.some((c) => c.id === callId));
}

/** The keys of a node's ancestors and descendants, itself included: what stays inked when it is selected. */
export function lineage(node: GraphNode): Set<string> {
  const keep = new Set<string>([node.key]);
  for (let p = node.parent; p; p = p.parent) keep.add(p.key);
  const down = [...node.children];
  while (down.length) {
    const n = down.pop()!;
    keep.add(n.key);
    down.push(...n.children);
  }
  return keep;
}

/** The group key whose opening would show this call on its own, if it is inside a closed group. */
export function groupKeyFor(graph: CallGraph, callId: string): string | undefined {
  const n = nodeForCall(graph, callId);
  return n && n.group ? n.key : undefined;
}
