/*
 * The fleet map's model: agent nodes in columns by how deep they sit in the call chain, entry nodes on the left,
 * each node one column right of its deepest caller. Cycles are cut where a depth-first walk from the entry nodes
 * meets a node already on its path; those edges draw as loops under the cards. Inside a column, nodes sort by
 * the mean row of their callers (two sweeps), which removes most crossings. Pure, unit-tested.
 */

export interface FleetEdgeIn {
  caller: string;
  callee: string;
  calls: number;
  failed: number;
  p50_ms: number;
  p95_ms: number;
}

export interface FleetNodeIn {
  node: string;
  runs: number;
  calls: number;
  failed: number;
  p95_ms: number;
}

export interface FleetNode extends FleetNodeIn {
  depth: number;
  row: number;
  x: number;
  y: number;
  /** Nodes it calls, and nodes that call it. */
  out: FleetEdge[];
  in: FleetEdge[];
}

export interface FleetEdge extends FleetEdgeIn {
  from: FleetNode;
  to: FleetNode;
  /** True when the edge runs right to left or within a column (a cut cycle). */
  back: boolean;
}

export interface FleetGraph {
  nodes: FleetNode[];
  edges: FleetEdge[];
  byId: Map<string, FleetNode>;
  width: number;
  height: number;
  maxCalls: number;
}

export function buildFleetGraph(
  nodesIn: FleetNodeIn[],
  edgesIn: FleetEdgeIn[],
  spec: { colW: number; rowH: number },
  /** Registered nodes with no calls in the window still get a card. */
  registered: string[] = [],
): FleetGraph {
  const byId = new Map<string, FleetNode>();
  const add = (n: FleetNodeIn) => {
    if (!byId.has(n.node)) byId.set(n.node, { ...n, depth: 0, row: 0, x: 0, y: 0, out: [], in: [] });
    return byId.get(n.node)!;
  };
  for (const n of nodesIn) add(n);
  for (const id of registered) add({ node: id, runs: 0, calls: 0, failed: 0, p95_ms: 0 });
  const edges: FleetEdge[] = [];
  for (const e of edgesIn) {
    const from = add({ node: e.caller, runs: 0, calls: 0, failed: 0, p95_ms: 0 });
    const to = add({ node: e.callee, runs: 0, calls: 0, failed: 0, p95_ms: 0 });
    const fe: FleetEdge = { ...e, from, to, back: false };
    edges.push(fe);
    from.out.push(fe);
    to.in.push(fe);
  }
  const nodes = [...byId.values()].sort((a, b) => b.runs - a.runs || b.calls - a.calls || a.node.localeCompare(b.node));

  // Cut cycles: depth-first from the entry nodes (busiest first), marking edges into the current path.
  const state = new Map<FleetNode, 1 | 2>();
  const visit = (n: FleetNode) => {
    state.set(n, 1);
    for (const e of [...n.out].sort((a, b) => b.calls - a.calls)) {
      const s = state.get(e.to);
      if (s === 1) e.back = true;
      else if (!s) visit(e.to);
    }
    state.set(n, 2);
  };
  const entries = nodes.filter((n) => n.in.length === 0 || n.runs > 0);
  for (const n of entries) if (!state.has(n)) visit(n);
  for (const n of nodes) if (!state.has(n)) visit(n);

  // Longest path over the forward edges, in topological order.
  const indeg = new Map<FleetNode, number>();
  for (const n of nodes) indeg.set(n, n.in.filter((e) => !e.back).length);
  const queue = nodes.filter((n) => indeg.get(n) === 0);
  for (let i = 0; i < queue.length; i++) {
    const n = queue[i];
    for (const e of n.out) {
      if (e.back) continue;
      e.to.depth = Math.max(e.to.depth, n.depth + 1);
      indeg.set(e.to, indeg.get(e.to)! - 1);
      if (indeg.get(e.to) === 0) queue.push(e.to);
    }
  }

  // A node nothing calls and that calls nothing sits in the first column, after the connected ones.
  const cols: FleetNode[][] = [];
  for (const n of nodes) (cols[n.depth] ??= []).push(n);
  for (const col of cols) col.sort((a, b) => Number(a.in.length + a.out.length === 0) - Number(b.in.length + b.out.length === 0));
  const setRows = () => cols.forEach((col) => col.forEach((n, i) => (n.row = i)));
  setRows();
  const bary = (n: FleetNode, side: "in" | "out") => {
    const list = side === "in" ? n.in.filter((e) => !e.back).map((e) => e.from) : n.out.filter((e) => !e.back).map((e) => e.to);
    if (!list.length) return n.row;
    return list.reduce((s, m) => s + m.row, 0) / list.length;
  };
  for (let sweep = 0; sweep < 2; sweep++) {
    for (let d = 1; d < cols.length; d++) {
      cols[d].sort((a, b) => bary(a, "in") - bary(b, "in") || b.calls - a.calls);
      cols[d].forEach((n, i) => (n.row = i));
    }
    for (let d = cols.length - 2; d >= 0; d--) {
      const isolated = cols[d].filter((n) => n.in.length + n.out.length === 0);
      const linked = cols[d].filter((n) => n.in.length + n.out.length > 0).sort((a, b) => bary(a, "out") - bary(b, "out") || b.calls - a.calls);
      cols[d] = [...linked, ...isolated];
      cols[d].forEach((n, i) => (n.row = i));
    }
  }

  // Columns centre on the tallest one.
  const tallest = Math.max(1, ...cols.map((c) => c?.length ?? 0));
  cols.forEach((col, d) => {
    const offset = ((tallest - col.length) * spec.rowH) / 2;
    col.forEach((n, i) => {
      n.x = d * spec.colW;
      n.y = offset + i * spec.rowH;
    });
  });

  const maxCalls = Math.max(1, ...edges.map((e) => e.calls));
  return { nodes, edges, byId, width: Math.max(1, cols.length) * spec.colW, height: tallest * spec.rowH, maxCalls };
}

/** Everything that would lose a callee if `id` went down: its callers, their callers, and so on. */
export function upstreamOf(g: FleetGraph, id: string): Set<string> {
  const out = new Set<string>();
  const start = g.byId.get(id);
  if (!start) return out;
  const stack = [start];
  while (stack.length) {
    const n = stack.pop()!;
    for (const e of n.in) {
      if (out.has(e.from.node) || e.from.node === id) continue;
      out.add(e.from.node);
      stack.push(e.from);
    }
  }
  return out;
}

/** "3.2%" for a failure share, "<0.1%" when tiny, "" for none. */
export function failShare(failed: number, calls: number): string {
  if (!failed || !calls) return "";
  const p = (failed / calls) * 100;
  if (p < 0.1) return "<0.1%";
  return `${p < 10 ? p.toFixed(1) : Math.round(p)}%`;
}
