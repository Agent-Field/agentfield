/**
 * The run list's columns: which show, in what order, how wide. One layout per browser, kept in localStorage; a
 * stored layout missing a column (one added later) gets it back in its default place.
 *
 * Rows keep one fixed height so the list stays virtualised at any run count; a column only changes width.
 */

export type ColumnId = "run" | "input" | "cause" | "steps" | "nodes" | "started" | "duration";

export interface ColumnDef {
  id: ColumnId;
  label: string;
  /** Default width in px. */
  width: number;
  /** Narrowest it can be dragged, in px. */
  min: number;
  /** Shown while the preview is open. */
  compact: boolean;
  /** Can't be hidden or moved: the run name opens the run. */
  fixed?: boolean;
  align?: "right";
}

export const COLUMN_DEFS: ColumnDef[] = [
  { id: "run", label: "Run", width: 240, min: 160, compact: true, fixed: true },
  { id: "input", label: "Input", width: 200, min: 96, compact: false },
  { id: "cause", label: "Cause", width: 320, min: 120, compact: true },
  { id: "steps", label: "Steps", width: 64, min: 48, compact: false, align: "right" },
  { id: "nodes", label: "Nodes", width: 96, min: 64, compact: false },
  { id: "started", label: "Started", width: 88, min: 72, compact: true },
  { id: "duration", label: "Duration", width: 128, min: 88, compact: true, align: "right" },
];

const BY_ID = new Map(COLUMN_DEFS.map((c) => [c.id, c]));
export const columnDef = (id: ColumnId): ColumnDef => BY_ID.get(id)!;

export interface ColumnLayout {
  order: ColumnId[];
  hidden: ColumnId[];
  widths: Partial<Record<ColumnId, number>>;
}

export const DEFAULT_LAYOUT: ColumnLayout = { order: COLUMN_DEFS.map((c) => c.id), hidden: [], widths: {} };

/** A stored layout made safe: unknown ids dropped, missing ones put back at their default place, run kept first and shown. */
export function normalizeLayout(raw: unknown): ColumnLayout {
  if (!raw || typeof raw !== "object") return DEFAULT_LAYOUT;
  const r = raw as Partial<ColumnLayout>;
  const known = (v: unknown): v is ColumnId => typeof v === "string" && BY_ID.has(v as ColumnId);
  const order = Array.isArray(r.order) ? [...new Set(r.order.filter(known))] : [];
  for (const [i, c] of COLUMN_DEFS.entries()) {
    if (!order.includes(c.id)) order.splice(Math.min(i, order.length), 0, c.id);
  }
  const withoutRun = order.filter((id) => id !== "run");
  const hidden = Array.isArray(r.hidden) ? [...new Set(r.hidden.filter(known))].filter((id) => !columnDef(id).fixed) : [];
  const widths: Partial<Record<ColumnId, number>> = {};
  if (r.widths && typeof r.widths === "object") {
    for (const [id, w] of Object.entries(r.widths)) {
      if (known(id) && typeof w === "number" && Number.isFinite(w)) widths[id] = Math.max(columnDef(id).min, Math.round(w));
    }
  }
  return { order: ["run", ...withoutRun], hidden, widths };
}

/** The columns on screen, in order. With the preview open only the compact set shows. */
export function visibleColumns(layout: ColumnLayout, compact: boolean): ColumnDef[] {
  return layout.order.map(columnDef).filter((c) => !layout.hidden.includes(c.id) && (!compact || c.compact));
}

/**
 * The grid template: the select box, the columns, the picker. The cause column (or the run column when cause is
 * hidden) takes the spare width; the rest keep their px width.
 */
export function gridTemplate(layout: ColumnLayout, cols: ColumnDef[]): string {
  const flex: ColumnId = cols.some((c) => c.id === "cause") ? "cause" : "run";
  const parts = cols.map((c) => {
    const w = layout.widths[c.id] ?? c.width;
    return c.id === flex ? `minmax(${layout.widths[c.id] ?? c.min}px, 1fr)` : `${w}px`;
  });
  return ["2.25rem", ...parts, "1.75rem"].join(" ");
}

export function toggleColumn(layout: ColumnLayout, id: ColumnId): ColumnLayout {
  if (columnDef(id).fixed) return layout;
  const hidden = layout.hidden.includes(id) ? layout.hidden.filter((x) => x !== id) : [...layout.hidden, id];
  return { ...layout, hidden };
}

/** Moves a column one place earlier (-1) or later (+1). Run stays first. */
export function moveColumn(layout: ColumnLayout, id: ColumnId, by: -1 | 1): ColumnLayout {
  const order = [...layout.order];
  const i = order.indexOf(id);
  const j = i + by;
  if (i < 1 || j < 1 || j >= order.length) return layout;
  [order[i], order[j]] = [order[j], order[i]];
  return { ...layout, order };
}

export function resizeColumn(layout: ColumnLayout, id: ColumnId, px: number | undefined): ColumnLayout {
  const widths = { ...layout.widths };
  if (px === undefined) delete widths[id];
  else widths[id] = Math.max(columnDef(id).min, Math.round(px));
  return { ...layout, widths };
}

const KEY = "agentfield.runs.columns.v1";

export function loadLayout(): ColumnLayout {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? normalizeLayout(JSON.parse(raw)) : DEFAULT_LAYOUT;
  } catch {
    return DEFAULT_LAYOUT;
  }
}

export function saveLayout(layout: ColumnLayout): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(layout));
  } catch {
    /* kept for this page view only */
  }
}
