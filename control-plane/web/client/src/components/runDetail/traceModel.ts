import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import { normalizeExecutionStatus } from "@/utils/status";

/*
 * The run detail page's one model of a run: a tree of calls on one time axis.
 *
 * Built once per DAG response and shared by every view on the page (the waterfall, the graph, the cause line,
 * the detail pane), so a selection, a fold or a zoom means the same thing everywhere. Pure functions only: no
 * React, no DOM, so it is unit-tested at 10,000 calls.
 */

export const BAD = new Set(["failed", "timeout"]);
export const LIVE = new Set(["running", "pending", "queued", "waiting", "paused"]);

export interface CallNode {
  id: string;
  step: WorkflowDAGLightweightNode;
  status: string;
  parent: CallNode | null;
  children: CallNode[];
  /** Sibling groups of this call's children, in start order. A group of one is a plain call. */
  groups: CallGroup[];
  depth: number;
  startMs: number;
  /** start + duration_ms when the API gives it (millisecond exact); else completed_at; else now for a live call. */
  endMs: number;
  /** Time this call spent with none of its own calls running: total minus the union of its children. */
  selfMs: number;
  /** The union of its children's spans, as [start, end] pairs, for drawing own time against waiting time. */
  childCover: [number, number][];
  descendants: number;
  failedBelow: number;
  activeBelow: number;
  spanStartMs: number;
  spanEndMs: number;
  /** Position in depth-first order: the order rows appear in when everything is open. */
  order: number;
}

/** Repeated sibling calls to the same reasoner on the same agent node: "process_order ×12". */
export interface CallGroup {
  /** Stable id: parent call id + agent + reasoner. */
  id: string;
  parent: CallNode;
  agent: string;
  reasoner: string;
  members: CallNode[];
  failed: number;
  timedOut: number;
  active: number;
  p50Ms: number;
  p95Ms: number;
  maxMs: number;
  startMs: number;
  endMs: number;
  /** Calls inside the members, the members themselves excluded. */
  inside: number;
}

export interface TraceModel {
  root: CallNode;
  byId: Map<string, CallNode>;
  /** The group each grouped call belongs to. */
  groupOf: Map<string, CallGroup>;
  startMs: number;
  endMs: number;
  agents: string[];
  maxDepth: number;
  /** Failed and timed-out calls, in row order. */
  failures: CallNode[];
  size: number;
}

/** Siblings to one reasoner fold into a group at this many. */
export const GROUP_MIN = 3;

function ms(iso?: string): number | null {
  if (!iso) return null;
  const t = Date.parse(iso);
  return Number.isNaN(t) ? null : t;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const i = Math.min(sorted.length - 1, Math.max(0, Math.ceil(p * sorted.length) - 1));
  return sorted[i];
}

/** Merge [start, end] intervals into a sorted disjoint union. */
export function unionIntervals(spans: [number, number][]): [number, number][] {
  if (spans.length === 0) return [];
  const s = [...spans].sort((a, b) => a[0] - b[0]);
  const out: [number, number][] = [[s[0][0], s[0][1]]];
  for (let i = 1; i < s.length; i++) {
    const last = out[out.length - 1];
    if (s[i][0] <= last[1]) last[1] = Math.max(last[1], s[i][1]);
    else out.push([s[i][0], s[i][1]]);
  }
  return out;
}

/** Build the call tree from the flat timeline; null for an empty run. */
export function buildTrace(timeline: WorkflowDAGLightweightNode[] | undefined, nowMs = Date.now()): TraceModel | null {
  if (!timeline || timeline.length === 0) return null;
  const byId = new Map<string, CallNode>();
  for (const step of timeline) {
    const status = normalizeExecutionStatus(step.status);
    const start = ms(step.started_at) ?? nowMs;
    // started_at and completed_at come at one-second precision; duration_ms is exact. Prefer it.
    const end =
      step.duration_ms != null
        ? start + step.duration_ms
        : (ms(step.completed_at) ?? (LIVE.has(status) ? nowMs : start));
    const endMs = Math.max(start, end);
    byId.set(step.execution_id, {
      id: step.execution_id,
      step,
      status,
      parent: null,
      children: [],
      groups: [],
      depth: 0,
      startMs: start,
      endMs,
      selfMs: endMs - start,
      childCover: [],
      descendants: 0,
      failedBelow: 0,
      activeBelow: 0,
      spanStartMs: start,
      spanEndMs: endMs,
      order: 0,
    });
  }
  const tops: CallNode[] = [];
  for (const node of byId.values()) {
    const parent = node.step.parent_execution_id ? byId.get(node.step.parent_execution_id) : undefined;
    if (parent && parent !== node) {
      node.parent = parent;
      parent.children.push(node);
    } else {
      tops.push(node);
    }
  }
  tops.sort((a, b) => a.startMs - b.startMs);
  const root = tops.find((n) => n.step.workflow_depth === 0) ?? tops[0];
  for (const orphan of tops) {
    if (orphan !== root) {
      orphan.parent = root;
      root.children.push(orphan);
    }
  }

  // Pre-order walk (iterative: a 10,000-call run must not blow the stack).
  const pre: CallNode[] = [];
  const stack: CallNode[] = [root];
  while (stack.length) {
    const n = stack.pop()!;
    n.depth = n.parent ? n.parent.depth + 1 : 0;
    pre.push(n);
    n.children.sort((a, b) => a.startMs - b.startMs || a.id.localeCompare(b.id));
    for (let i = n.children.length - 1; i >= 0; i--) stack.push(n.children[i]);
  }
  const groupOf = new Map<string, CallGroup>();
  const failures: CallNode[] = [];
  let maxDepth = 0;
  pre.forEach((n, i) => {
    n.order = i;
    maxDepth = Math.max(maxDepth, n.depth);
    if (BAD.has(n.status)) failures.push(n);
  });
  // Post-order: fold counts and spans upward, then own time and sibling groups.
  for (let i = pre.length - 1; i >= 0; i--) {
    const n = pre[i];
    for (const c of n.children) {
      n.descendants += 1 + c.descendants;
      n.failedBelow += c.failedBelow + (BAD.has(c.status) ? 1 : 0);
      n.activeBelow += c.activeBelow + (LIVE.has(c.status) ? 1 : 0);
      n.spanStartMs = Math.min(n.spanStartMs, c.spanStartMs);
      n.spanEndMs = Math.max(n.spanEndMs, c.spanEndMs);
    }
    if (n.children.length) {
      const cover = unionIntervals(
        n.children.map((c) => [Math.max(n.startMs, c.startMs), Math.min(n.endMs, c.endMs)] as [number, number]).filter(([a, b]) => b > a),
      );
      n.childCover = cover;
      n.selfMs = n.endMs - n.startMs - cover.reduce((s, [a, b]) => s + (b - a), 0);
    }
    n.groups = groupChildren(n, groupOf);
  }
  const agents: string[] = [];
  for (const n of pre) if (!agents.includes(n.step.agent_node_id)) agents.push(n.step.agent_node_id);
  return {
    root,
    byId,
    groupOf,
    startMs: root.spanStartMs,
    endMs: Math.max(root.spanEndMs, root.spanStartMs + 1),
    agents,
    maxDepth,
    failures,
    size: byId.size,
  };
}

function groupChildren(parent: CallNode, groupOf: Map<string, CallGroup>): CallGroup[] {
  const byKey = new Map<string, CallNode[]>();
  for (const c of parent.children) {
    const key = `${c.step.agent_node_id}\u0000${c.step.reasoner_id}`;
    const list = byKey.get(key);
    if (list) list.push(c);
    else byKey.set(key, [c]);
  }
  const groups: CallGroup[] = [];
  for (const members of byKey.values()) {
    const first = members[0];
    const durations = members.map((m) => m.endMs - m.startMs).sort((a, b) => a - b);
    const group: CallGroup = {
      id: `${parent.id}/${first.step.agent_node_id}.${first.step.reasoner_id}`,
      parent,
      agent: first.step.agent_node_id,
      reasoner: first.step.reasoner_id,
      members,
      failed: members.filter((m) => m.status === "failed").length,
      timedOut: members.filter((m) => m.status === "timeout").length,
      active: members.filter((m) => LIVE.has(m.status)).length,
      p50Ms: percentile(durations, 0.5),
      p95Ms: percentile(durations, 0.95),
      maxMs: durations[durations.length - 1] ?? 0,
      startMs: members.reduce((v, m) => Math.min(v, m.spanStartMs), Infinity),
      endMs: members.reduce((v, m) => Math.max(v, m.spanEndMs), -Infinity),
      inside: members.reduce((s, m) => s + m.descendants, 0),
    };
    groups.push(group);
    if (members.length >= GROUP_MIN) for (const m of members) groupOf.set(m.id, group);
  }
  return groups.sort((a, b) => a.members[0].order - b.members[0].order);
}

// ── Rows ──────────────────────────────────────────────────────────────────────────────────────────────

export type TraceRow =
  | {
      kind: "call";
      key: string;
      node: CallNode;
      depth: number;
      hasChildren: boolean;
      open: boolean;
      /** Inside an open repeat group: drawn one step in, under the group row. */
      inGroup: boolean;
    }
  | { kind: "group"; key: string; group: CallGroup; depth: number; open: boolean }
  /**
   * A call the access layer refused or held: it never ran, so it hangs under the call that made it. Identical
   * blocks under one caller (same target, call, reason and policy) share one row: `members` holds them all, and
   * the row opens to list each with its own time (`inGroup` rows).
   */
  | {
      kind: "refusal";
      key: string;
      refusal: Refusal;
      members: Refusal[];
      open: boolean;
      inGroup: boolean;
      caller: CallNode;
      depth: number;
    };

/**
 * Which calls and groups are open. A call is open unless folded; a group is closed unless opened. Defaults: a
 * healthy call with more than `foldAbove` calls under it folds; repeat groups start closed; the path to the cause
 * is open.
 */
export interface FoldState {
  folded: Set<string>;
  openGroups: Set<string>;
}

export function defaultFolds(model: TraceModel, foldAbove = 24, rowBudget = 40): FoldState {
  const folded = new Set<string>();
  for (const n of model.byId.values()) {
    if (n === model.root || n.children.length === 0) continue;
    const healthy = n.failedBelow === 0 && n.activeBelow === 0;
    // A healthy call inside a repeat group folds: an opened group reads as one line per repeat.
    if (healthy && (n.descendants > foldAbove || model.groupOf.has(n.id))) folded.add(n.id);
  }
  // Then open groups, shallowest first, while the page still fits in about one screen of rows: a run of two
  // rows says less than the same run with its one group open.
  const state: FoldState = { folded, openGroups: new Set() };
  let rows = flattenRows(model, state).length;
  const queue: CallGroup[] = [];
  const pushGroups = (n: CallNode) => {
    if (folded.has(n.id)) return;
    for (const g of n.groups) {
      if (g.members.length >= GROUP_MIN) queue.push(g);
      else for (const m of g.members) pushGroups(m);
    }
  };
  pushGroups(model.root);
  while (queue.length) {
    const g = queue.shift()!;
    if (rows + g.members.length > rowBudget) continue;
    state.openGroups.add(g.id);
    rows += g.members.length;
    for (const m of g.members) pushGroups(m);
  }
  return state;
}

/** Open every call and group between the root and `id`, so the call is a visible row. */
export function reveal(model: TraceModel, id: string, s: FoldState): FoldState {
  const node = model.byId.get(id);
  if (!node) return s;
  const folded = new Set(s.folded);
  const openGroups = new Set(s.openGroups);
  for (let n: CallNode | null = node; n; n = n.parent) {
    if (n !== node) folded.delete(n.id);
    const g = model.groupOf.get(n.id);
    if (g) openGroups.add(g.id);
  }
  return { folded, openGroups };
}

/**
 * The visible rows, depth first. With a `match` set (a search), every call whose subtree holds a match is shown
 * and folds and groups are ignored, so a hit is never hidden behind a fold.
 */
export function flattenRows(model: TraceModel, s: FoldState, match?: Set<string> | null, refusals?: RefusalIndex | null): TraceRow[] {
  const rows: TraceRow[] = [];
  if (match) {
    const keep = new Set<string>();
    for (const id of match) for (let n = model.byId.get(id) ?? null; n && !keep.has(n.id); n = n.parent) keep.add(n.id);
    const walk = (n: CallNode) => {
      if (!keep.has(n.id)) return;
      rows.push({ kind: "call", key: n.id, node: n, depth: n.depth, hasChildren: n.children.length > 0, open: true, inGroup: false });
      for (const c of n.children) walk(c);
    };
    walk(model.root);
    return rows;
  }
  // Iterative so a deep run cannot overflow; each frame is a node to emit at a visual depth.
  type Frame =
    | { node: CallNode; depth: number; inGroup: boolean }
    | { group: CallGroup; depth: number }
    | { refusals: RefusalGroup; caller: CallNode; depth: number; inGroup: boolean };
  const stack: Frame[] = [{ node: model.root, depth: 0, inGroup: false }];
  while (stack.length) {
    const f = stack.pop()!;
    if ("refusals" in f) {
      const g = f.refusals;
      if (g.members.length === 1) {
        const r = g.members[0];
        rows.push({ kind: "refusal", key: `refusal-${r.id}`, refusal: r, members: g.members, open: false, inGroup: f.inGroup, caller: f.caller, depth: f.depth });
        continue;
      }
      const key = `refusals-${f.caller.id}-${g.key}`;
      const open = s.openGroups.has(key);
      rows.push({ kind: "refusal", key, refusal: g.members[0], members: g.members, open, inGroup: false, caller: f.caller, depth: f.depth });
      if (open) {
        for (let i = g.members.length - 1; i >= 0; i--)
          stack.push({ refusals: { key: g.members[i].id, members: [g.members[i]] }, caller: f.caller, depth: f.depth + 1, inGroup: true });
      }
      continue;
    }
    if ("group" in f) {
      const open = s.openGroups.has(f.group.id);
      rows.push({ kind: "group", key: f.group.id, group: f.group, depth: f.depth, open });
      if (open) for (let i = f.group.members.length - 1; i >= 0; i--) stack.push({ node: f.group.members[i], depth: f.depth + 1, inGroup: true });
      continue;
    }
    const n = f.node;
    const open = n.children.length > 0 && !s.folded.has(n.id);
    rows.push({ kind: "call", key: n.id, node: n, depth: f.depth, hasChildren: n.children.length > 0, open, inGroup: f.inGroup });
    // Refused calls come after the call's own calls: pushed first, so they pop last.
    const refused = refusals?.get(n.id);
    if (refused && (open || n.children.length === 0)) {
      const groups = groupRefusals(refused);
      for (let i = groups.length - 1; i >= 0; i--) stack.push({ refusals: groups[i], caller: n, depth: f.depth + 1, inGroup: false });
    }
    if (!open) continue;
    for (let i = n.groups.length - 1; i >= 0; i--) {
      const g = n.groups[i];
      if (g.members.length >= GROUP_MIN) stack.push({ group: g, depth: f.depth + 1 });
      else for (let j = g.members.length - 1; j >= 0; j--) stack.push({ node: g.members[j], depth: f.depth + 1, inGroup: false });
    }
  }
  // Groups interleave with plain calls by first start; the stack emitted groups in group order, which is start order.
  return rows;
}

// ── Cause ─────────────────────────────────────────────────────────────────────────────────────────────

export interface RunCauseInfo {
  node: CallNode;
  /** Failed or timed-out calls in the run. */
  failing: number;
  total: number;
  /** For a call that timed out after its own calls ended: how long it sat with nothing running. */
  idleMs: number | null;
  /** When the last of its own calls finished, as an offset from the run's start. */
  lastChildEndOffsetMs: number | null;
}

/** Where the run went wrong: the deepest failing call on the earliest failing path. Null for a run that did not. */
export function findCause(model: TraceModel): RunCauseInfo | null {
  const bad = (n: CallNode) => BAD.has(n.status);
  let at: CallNode | null = bad(model.root) || model.root.failedBelow > 0 ? model.root : null;
  while (at) {
    const next: CallNode | undefined = at.children.find((c) => bad(c) || c.failedBelow > 0);
    if (!next) break;
    at = next;
  }
  if (!at || !bad(at)) return null;
  let idleMs: number | null = null;
  let lastChildEndOffsetMs: number | null = null;
  if (at.status === "timeout" && at.children.length) {
    const lastEnd = Math.max(...at.children.map((c) => c.spanEndMs));
    if (at.endMs - lastEnd > 0) {
      idleMs = at.endMs - lastEnd;
      lastChildEndOffsetMs = lastEnd - model.startMs;
    }
  }
  return { node: at, failing: model.failures.length, total: model.size, idleMs, lastChildEndOffsetMs };
}

// ── Critical path ─────────────────────────────────────────────────────────────────────────────────────

/**
 * The calls the run waited on: from the root, walk back from its end through the child that finished last
 * before the cursor, then the one before that child started, and so on down every level.
 */
export function criticalPath(model: TraceModel): Set<string> {
  const out = new Set<string>();
  const stack: { node: CallNode; cutoff: number }[] = [{ node: model.root, cutoff: model.root.endMs }];
  while (stack.length) {
    const { node, cutoff } = stack.pop()!;
    out.add(node.id);
    // Latest end first. The cursor only moves back, so a child that starts at or after it never qualifies later:
    // one pass, and the first child that started before the cursor is the one the parent waited on last.
    const byEnd = [...node.children].sort((a, b) => b.endMs - a.endMs);
    let cursor = Math.min(cutoff, node.endMs);
    for (const c of byEnd) {
      if (c.startMs >= cursor) continue;
      stack.push({ node: c, cutoff: Math.min(cursor, c.endMs) });
      cursor = c.startMs;
      if (cursor <= node.startMs) break;
    }
  }
  return out;
}

// ── Time axis ─────────────────────────────────────────────────────────────────────────────────────────

/** One piece of the axis: real time from t0 to t1 drawn from x0 to x1 (fractions of the plot). */
export interface AxisSegment {
  t0: number;
  t1: number;
  x0: number;
  x1: number;
  /** A stretch where no call started or ended, drawn narrow with a break mark. */
  gap: boolean;
}

export interface TimeAxis {
  startMs: number;
  endMs: number;
  segments: AxisSegment[];
  /** Real time to a fraction of the plot. */
  x: (t: number) => number;
  /** A fraction of the plot back to real time. */
  t: (x: number) => number;
  compressed: boolean;
  /** Total time hidden in gaps. */
  hiddenMs: number;
}

/** A gap is drawn narrow when it is longer than this share of the run and longer than GAP_MIN_MS. */
export const GAP_SHARE = 0.25;
export const GAP_MIN_MS = 5_000;
/** The width a collapsed gap keeps, as a share of the plot: room for its "20s idle" label. */
export const GAP_WIDTH = 0.08;
/** All gaps together never take more than this share. */
const GAP_TOTAL_MAX = 0.3;

/**
 * A time axis that can fold idle stretches. Events are every call's start and end; a stretch between two events
 * that is long both in absolute time and as a share of the run (an agent waiting out a timeout) is drawn narrow,
 * and the busy stretches share the rest of the width in proportion to their length.
 */
export function buildAxis(model: TraceModel, compress: boolean): TimeAxis {
  const startMs = model.startMs;
  const endMs = model.endMs;
  const span = Math.max(1, endMs - startMs);
  const linear: TimeAxis = {
    startMs,
    endMs,
    segments: [{ t0: startMs, t1: endMs, x0: 0, x1: 1, gap: false }],
    x: (t) => (t - startMs) / span,
    t: (x) => startMs + x * span,
    compressed: false,
    hiddenMs: 0,
  };
  if (!compress) return linear;
  const events = new Set<number>([startMs, endMs]);
  for (const n of model.byId.values()) {
    events.add(n.startMs);
    events.add(n.endMs);
  }
  const ev = [...events].sort((a, b) => a - b);
  const gaps: [number, number][] = [];
  for (let i = 1; i < ev.length; i++) {
    const d = ev[i] - ev[i - 1];
    if (d > GAP_MIN_MS && d > span * GAP_SHARE) gaps.push([ev[i - 1], ev[i]]);
  }
  if (gaps.length === 0) return linear;
  const pieces: { t0: number; t1: number; gap: boolean }[] = [];
  let cur = startMs;
  for (const [a, b] of gaps) {
    if (a > cur) pieces.push({ t0: cur, t1: a, gap: false });
    pieces.push({ t0: a, t1: b, gap: true });
    cur = b;
  }
  if (endMs > cur) pieces.push({ t0: cur, t1: endMs, gap: false });
  const hiddenMs = gaps.reduce((s, [a, b]) => s + (b - a), 0);
  const busyMs = Math.max(1, span - hiddenMs);
  const gapWidth = Math.min(GAP_WIDTH, GAP_TOTAL_MAX / gaps.length);
  const busyWidth = 1 - gapWidth * gaps.length;
  // A busy piece of zero length (the run's end right after a gap) still gets a sliver so its marks show.
  let x = 0;
  const segments: AxisSegment[] = pieces.map((p) => {
    const w = p.gap ? gapWidth : ((p.t1 - p.t0) / busyMs) * busyWidth;
    const seg = { ...p, x0: x, x1: x + w };
    x += w;
    return seg;
  });
  segments[segments.length - 1].x1 = 1;
  const xOf = (t: number) => {
    if (t <= startMs) return 0;
    if (t >= endMs) return 1;
    for (const s of segments) {
      if (t <= s.t1) return s.x0 + ((t - s.t0) / Math.max(1, s.t1 - s.t0)) * (s.x1 - s.x0);
    }
    return 1;
  };
  const tOf = (fx: number) => {
    for (const s of segments) {
      if (fx <= s.x1) return s.t0 + ((fx - s.x0) / Math.max(1e-9, s.x1 - s.x0)) * (s.t1 - s.t0);
    }
    return endMs;
  };
  return { startMs, endMs, segments, x: xOf, t: tOf, compressed: true, hiddenMs };
}

/** Round tick marks inside [t0, t1] (absolute ms), at most `max`, as absolute times. */
export function tickStep(span: number, max = 6): number {
  return TICK_STEPS.find((s) => span / s <= max) ?? TICK_STEPS[TICK_STEPS.length - 1];
}

export function ticksBetween(t0: number, t1: number, origin: number, max = 6): number[] {
  const span = t1 - t0;
  if (span <= 0) return [];
  const step = tickStep(span, max);
  const first = Math.ceil((t0 - origin) / step) * step + origin;
  const out: number[] = [];
  for (let t = first; t <= t1 + 1e-6; t += step) out.push(t);
  return out;
}

const TICK_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 15e3, 3e4, 6e4, 12e4, 3e5, 6e5, 9e5, 18e5, 36e5, 72e5, 216e5, 432e5, 864e5];

/** An axis tick's label, precise enough that ticks a step apart read apart ("20.005s" beside "20.010s"). */
export function formatTick(offsetMs: number, stepMs: number): string {
  if (offsetMs < 1000 || offsetMs >= 60_000 || stepMs >= 1000) return formatOffset(offsetMs);
  const decimals = Math.min(3, Math.ceil(Math.log10(1000 / stepMs) - 1e-9));
  return `${(offsetMs / 1000).toFixed(decimals)}s`;
}

/** "0", "250ms", "1.5s", "2m 5s", "1h 5m": offsets for the axis. */
export function formatOffset(offsetMs: number): string {
  if (offsetMs <= 0) return "0";
  if (offsetMs < 1000) return `${Math.round(offsetMs)}ms`;
  if (offsetMs < 60_000) return `${+(offsetMs / 1000).toFixed(offsetMs < 10_000 ? 1 : 0)}s`;
  if (offsetMs < 3_600_000) {
    const m = Math.floor(offsetMs / 60_000);
    const s = Math.round((offsetMs % 60_000) / 1000);
    return s ? `${m}m ${s}s` : `${m}m`;
  }
  const h = Math.floor(offsetMs / 3_600_000);
  const m = Math.round((offsetMs % 3_600_000) / 60_000);
  return m ? `${h}h ${m}m` : `${h}h`;
}

/** A log line's time from the run's start, to the millisecond: "0.012s", "20.004s", "11m 17.2s". */
export function formatLogOffset(offsetMs: number): string {
  const ms = Math.max(0, offsetMs);
  if (ms < 60_000) return `${(ms / 1000).toFixed(3)}s`;
  const m = Math.floor(ms / 60_000);
  return `${m}m ${((ms % 60_000) / 1000).toFixed(1)}s`;
}

/** One axis label. An anchor names where time resumes after a break; ticks after it count from the anchor. */
export interface AxisTick {
  t: number;
  /** Position in the visible window, 0 to 1. */
  f: number;
  label: string;
  anchor: boolean;
}

/** Where time resumes after an idle break: "20.0s", "11m 17s". */
export function formatAnchor(offsetMs: number): string {
  if (offsetMs < 1000 || offsetMs >= 60_000) return formatOffset(offsetMs);
  return `${(offsetMs / 1000).toFixed(1)}s`;
}

/**
 * The axis labels for a window [v0, v1] of the axis. Before any break they count from the run's start ("0", "1.5s").
 * After a break the first label is an anchor at the time work resumed ("20.0s") and the rest count from it
 * ("+20ms"), so 11 ms calls after a 20 s wait read as milliseconds, not as "20.02s … 20.10s". A busy stretch whose
 * start is off screen counts from the run's start again.
 */
export function axisTicks(axis: TimeAxis, origin: number, v0: number, v1: number, maxTicks = 6): AxisTick[] {
  const vw = Math.max(1e-9, v1 - v0);
  const tFrom = axis.t(v0);
  const tTo = axis.t(v1);
  const out: AxisTick[] = [];
  axis.segments.forEach((s, i) => {
    if (s.gap) return;
    const a = Math.max(s.t0, tFrom);
    const b = Math.min(s.t1, tTo);
    if (b < a || s.x1 < v0 || s.x0 > v1) return;
    const share = (Math.min(s.x1, v1) - Math.max(s.x0, v0)) / vw;
    const max = Math.max(1, Math.round(maxTicks * share));
    const fOf = (t: number) => (axis.x(t) - v0) / vw;
    const afterBreak = i > 0 && axis.segments[i - 1].gap && s.t0 >= tFrom;
    if (afterBreak) {
      out.push({ t: s.t0, f: fOf(s.t0), label: formatAnchor(s.t0 - origin), anchor: true });
      if (b <= a) return;
      // One label fewer: the anchor takes the first slot.
      const n = Math.max(1, max - 1);
      const step = tickStep(b - a, n);
      for (const t of ticksBetween(a, b, s.t0, n)) if (t > s.t0) out.push({ t, f: fOf(t), label: `+${formatTick(t - s.t0, step)}`, anchor: false });
      return;
    }
    if (b <= a) return;
    const step = tickStep(b - a, max);
    for (const t of ticksBetween(a, b, origin, max)) out.push({ t, f: fOf(t), label: t === origin ? "0" : formatTick(t - origin, step), anchor: false });
  });
  return out;
}

// ── Refusals ──────────────────────────────────────────────────────────────────────────────────────────

/** The access layer's answer to a call it did not let through: one access-policy decision. */
export interface PolicyRefusalSource {
  id: string | number;
  decided_at: string;
  decision: string;
  reason_code?: string | null;
  reason?: string | null;
  policy_name?: string | null;
  target_agent_id: string;
  target_function?: string | null;
  execution_id?: string | null;
}

/** A call that never ran: refused by an access policy, or held until its target's tags are approved. */
export interface Refusal {
  id: string;
  at: number;
  /** "held": waits on tag approval; "refused": denied by an access policy. */
  kind: "held" | "refused";
  target: string;
  fn: string;
  /** Short words for why. */
  why: string;
  policy: string | null;
  /** The call that made it: the decision's execution id. */
  callerId: string;
}

/** Refused and held calls by the id of the call that made them, in time order. */
export type RefusalIndex = Map<string, Refusal[]>;

const REASON_WORDS: Record<string, string> = {
  agent_pending_approval: "Awaiting tag approval",
  no_policy_matched: "No rule allows it",
  access_denied: "Denied by a rule",
};

/**
 * Index the run's policy decisions that were not "allow" by the call that made them. Structured fields only:
 * the decision, its reason code and the caller's execution id. A decision whose caller is not in the run hangs
 * under the run's first call.
 */
export function indexRefusals(model: TraceModel, decisions: PolicyRefusalSource[] | undefined): RefusalIndex {
  const out: RefusalIndex = new Map();
  for (const d of decisions ?? []) {
    if (d.decision === "allow") continue;
    const caller = d.execution_id && model.byId.has(d.execution_id) ? d.execution_id : model.root.id;
    const code = d.reason_code ?? "";
    // The decision happened while its caller ran. The DAG's start times are whole seconds, so a decision's exact
    // time can land outside the drawn span: keep it on the caller's bar.
    const c = model.byId.get(caller)!;
    const r: Refusal = {
      id: String(d.id),
      at: Math.min(c.endMs, Math.max(c.startMs, Date.parse(d.decided_at))),
      kind: d.decision === "pending_approval" ? "held" : "refused",
      target: d.target_agent_id,
      fn: d.target_function || "call",
      why: REASON_WORDS[code] ?? (d.reason?.trim() || "Refused"),
      policy: d.policy_name ?? null,
      callerId: caller,
    };
    const list = out.get(caller);
    if (list) list.push(r);
    else out.set(caller, [r]);
  }
  for (const list of out.values()) list.sort((a, b) => a.at - b.at);
  return out;
}

/** Identical blocks under one caller: same kind, target, call, reason and policy. */
export interface RefusalGroup {
  key: string;
  /** In time order; the first stands for the group. */
  members: Refusal[];
}

/** Groups a caller's blocks that would read the same, keeping the order of each group's first block. */
export function groupRefusals(list: Refusal[]): RefusalGroup[] {
  const out: RefusalGroup[] = [];
  const byKey = new Map<string, RefusalGroup>();
  for (const r of list) {
    const key = [r.kind, r.target, r.fn, r.why, r.policy ?? ""].join("\u0000");
    const g = byKey.get(key);
    if (g) g.members.push(r);
    else {
      const ng = { key: String(byKey.size), members: [r] };
      byKey.set(key, ng);
      out.push(ng);
    }
  }
  return out;
}

/** How many calls of the run were refused or held, and the first caller, for the run's "1 blocked" chip. */
export function refusalSummary(index: RefusalIndex, model: TraceModel): { count: number; refused: number; firstCallerId: string | null } {
  let count = 0;
  let refused = 0;
  let first: { at: number; id: string } | null = null;
  for (const [callerId, list] of index) {
    count += list.length;
    refused += list.filter((r) => r.kind === "refused").length;
    const at = list[0].at;
    const order = model.byId.get(callerId)?.order ?? 0;
    if (!first || at < first.at || (at === first.at && order < (model.byId.get(first.id)?.order ?? 0))) first = { at, id: callerId };
  }
  return { count, refused, firstCallerId: first?.id ?? null };
}

/** The version of the agent node that served a call, as "v1.2.0"; null when the call has none recorded. */
export function callVersion(step: WorkflowDAGLightweightNode): string | null {
  const v = step.agent_version?.trim();
  if (!v) return null;
  return /^\d/.test(v) ? `v${v}` : v;
}

// ── Search ────────────────────────────────────────────────────────────────────────────────────────────

/** Calls whose reasoner, agent node or id contains every word of the query. Null for an empty query. */
export function searchCalls(model: TraceModel, query: string): Set<string> | null {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return null;
  const out = new Set<string>();
  for (const n of model.byId.values()) {
    const hay = `${n.step.reasoner_id} ${n.step.agent_node_id} ${n.id} ${n.status}`.toLowerCase();
    if (words.every((w) => hay.includes(w))) out.add(n.id);
  }
  return out;
}

/**
 * How wide the tree column wants to be so the deepest call's name reads in full: its indent, the chevron and
 * status mark, the longest reasoner name and a repeat or "N inside" note. The plot takes the rest; the column
 * is capped by the layout so time never gets squeezed out.
 */
export function treeWidthPx(model: TraceModel): number {
  let longest = 0;
  for (const n of model.byId.values()) longest = Math.max(longest, n.step.reasoner_id?.length ?? 0);
  const depth = Math.min(model.maxDepth, 8);
  return Math.round(8 + depth * 16 + 44 + Math.min(longest, 36) * 7.6 + 84);
}
