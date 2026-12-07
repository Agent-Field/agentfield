import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { ArrowDown, ArrowUp, Check, Columns3 } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { Link } from "react-router";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Checkbox } from "@/components/ui/checkbox";
import { SortableHeaderCell } from "@/components/ui/CompactTable";
import { StatusIcon } from "@/components/ui/status-pill";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import { blockedRunTitle, getStatusLabel, isSucceededWithBlocks, normalizeExecutionStatus, runDisplayStatus } from "@/utils/status";
import { formatAbsoluteStarted, formatRelativeStarted } from "@/pages/runsPageUtils";
import type { RunLogRow } from "@/services/runLogApi";
import type { SortKey } from "./runLogQuery";
import { formatDuration } from "@/utils/duration";
import {
  COLUMN_DEFS,
  DEFAULT_LAYOUT,
  gridTemplate,
  loadLayout,
  moveColumn,
  resizeColumn,
  saveLayout,
  toggleColumn,
  visibleColumns,
  type ColumnDef,
  type ColumnId,
  type ColumnLayout,
} from "./runColumns";

export const ROW_HEIGHT = 34;
const HEADER_HEIGHT = 32;
// The loading skeleton's grid; the live list builds its own from the column layout (runColumns.ts).
export const COLUMNS = "grid-cols-[2.25rem_minmax(12rem,1.1fr)_minmax(9rem,0.8fr)_minmax(0,1.5fr)_5.5rem_var(--started-w)_8rem]";
// With the preview open: run, cause, started, duration.
const NARROW_PX = 900;
const NODE_MARKS = 4;

export function shortId(id: string): string {
  return id.length > 12 ? `${id.slice(0, 4)}…${id.slice(-6)}` : id;
}

function isFailure(status: string): boolean {
  return status === "failed" || status === "timeout" || status === "cancelled";
}

/** Fallback p95 per reasoner over the loaded rows, when the summary has none. */
const P95_MIN_RUNS = 20;
export function durationNorms(rows: RunLogRow[]): Map<string, number> {
  const by = new Map<string, number[]>();
  for (const r of rows) {
    if (r.duration_ms == null || !r.completed_at) continue;
    const key = `${r.agent}/${r.reasoner}`;
    const list = by.get(key);
    if (list) list.push(r.duration_ms);
    else by.set(key, [r.duration_ms]);
  }
  const out = new Map<string, number>();
  for (const [key, list] of by) {
    if (list.length < P95_MIN_RUNS) continue;
    list.sort((a, b) => a - b);
    out.set(key, list[Math.min(list.length - 1, Math.ceil(list.length * 0.95) - 1)]);
  }
  return out;
}

/** "15:11:54", or "Nov 9 15:11:54" when the window spans days. Local time, 24 h, seconds. */
export function formatStartedAt(iso: string, withDate: boolean): string {
  const d = new Date(iso);
  const t = d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  return withDate ? `${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${t}` : t;
}

export interface RunLogListHandle {
  focusRow: (index: number) => void;
  scrollToTop: () => void;
  scrollOffset: () => number;
}

interface RunLogListProps {
  rows: RunLogRow[];
  total: number | null;
  activeIndex: number;
  openRunId?: string;
  selected: Set<string>;
  freshIds: Set<string>;
  stale: boolean;
  now: number;
  hasMore: boolean;
  loadingMore: boolean;
  onLoadMore: () => void;
  onActivate: (index: number) => void;
  /** One click: the side preview. */
  onOpen: (row: RunLogRow) => void;
  /** Double click or Enter: the full run page. */
  onOpenFull: (row: RunLogRow) => void;
  onToggleSelect: (row: RunLogRow) => void;
  onPrefetch: (row: RunLogRow) => void;
  onScrollTopChange: (atTop: boolean) => void;
  onHoverChange: (hovering: boolean) => void;
  sort: SortKey;
  onSort: (sort: SortKey) => void;
  footer?: ReactNode;
  compact?: boolean;
  onHoverRow?: (row: RunLogRow | null) => void;
  /** p95 per `${agent}/${reasoner}`, from the reasoner summary. */
  p95?: Map<string, number>;
  /** The window spans more than a day: the started time carries its date. */
  withDate: boolean;
  /** Where to start scrolled, for Back. */
  initialOffset?: number;
  /** A run's full-page URL, keeping the list query for Back. */
  runHref: (row: RunLogRow) => string;
}

export const RunLogList = forwardRef<RunLogListHandle, RunLogListProps>(function RunLogList(
  {
    rows,
    total,
    activeIndex,
    openRunId,
    selected,
    freshIds,
    stale,
    now,
    hasMore,
    loadingMore,
    onLoadMore,
    onActivate,
    onOpen,
    onOpenFull,
    onToggleSelect,
    onPrefetch,
    onScrollTopChange,
    onHoverChange,
    sort,
    onSort,
    footer,
    compact: compactProp = false,
    onHoverRow,
    p95,
    withDate,
    initialOffset,
    runHref,
  },
  ref,
) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setNarrow(e.contentRect.width < NARROW_PX));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const compact = compactProp || narrow;
  const [layout, setLayoutState] = useState<ColumnLayout>(loadLayout);
  const setLayout = useCallback((next: ColumnLayout) => {
    setLayoutState(next);
    saveLayout(next);
  }, []);
  // The started column grows to carry the date when the window spans days.
  const effective = useMemo<ColumnLayout>(
    () => (withDate && layout.widths.started === undefined ? { ...layout, widths: { ...layout.widths, started: 136 } } : layout),
    [layout, withDate],
  );
  const cols = useMemo(() => visibleColumns(effective, compact), [effective, compact]);
  const template = useMemo(() => gridTemplate(effective, cols), [effective, cols]);
  const loadedNorms = useMemo(() => durationNorms(rows), [rows]);
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    getItemKey: (i) => rows[i].root_execution_id,
    overscan: 12,
    scrollMargin: HEADER_HEIGHT,
    scrollPaddingStart: HEADER_HEIGHT,
    initialOffset,
  });
  const items = virtualizer.getVirtualItems();

  useImperativeHandle(ref, () => ({
    focusRow: (index: number) => {
      virtualizer.scrollToIndex(index, { align: "auto" });
      requestAnimationFrame(() => {
        scrollRef.current?.querySelector<HTMLElement>(`[data-row-index="${index}"]`)?.focus({ preventScroll: true });
      });
    },
    scrollToTop: () => virtualizer.scrollToOffset(0),
    scrollOffset: () => scrollRef.current?.scrollTop ?? 0,
  }));

  const last = items.length ? items[items.length - 1].index : -1;
  useEffect(() => {
    if (hasMore && !loadingMore && last >= rows.length - 20) onLoadMore();
  }, [last, rows.length, hasMore, loadingMore, onLoadMore]);

  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      onActivate(Math.min(rows.length - 1, Math.max(0, activeIndex + (e.key === "ArrowDown" ? 1 : -1))));
    }
  };

  const headLabel = (c: ColumnDef) => {
    if (c.id === "started")
      return (
        <SortableHeaderCell
          label="Started"
          field="started"
          sortBy={sort === "newest" || sort === "oldest" ? "started" : ""}
          sortOrder={sort === "oldest" ? "asc" : "desc"}
          onSortChange={() => onSort(sort === "newest" ? "oldest" : "newest")}
        />
      );
    if (c.id === "duration")
      return (
        <SortableHeaderCell
          label="Duration"
          field="duration"
          align="right"
          sortBy={sort === "longest" || sort === "shortest" ? "duration" : ""}
          sortOrder={sort === "shortest" ? "asc" : "desc"}
          onSortChange={() => onSort(sort === "longest" ? "shortest" : "longest")}
        />
      );
    return <span className={cn("block truncate text-meta font-medium text-muted-foreground", c.align === "right" && "text-right")}>{c.label}</span>;
  };
  const ariaSort = (id: ColumnId) =>
    id === "started"
      ? sort === "newest" ? "descending" : sort === "oldest" ? "ascending" : "none"
      : id === "duration"
        ? sort === "longest" ? "descending" : sort === "shortest" ? "ascending" : "none"
        : undefined;

  return (
    <div
      ref={scrollRef}
      className="group/list relative min-h-0 flex-1 overflow-y-auto overscroll-contain [scrollbar-gutter:stable]"
      style={{ ["--started-w" as string]: withDate ? "8.5rem" : "5.5rem" }}
      onScroll={(e) => onScrollTopChange(e.currentTarget.scrollTop < 8)}
      onPointerEnter={() => onHoverChange(true)}
      onPointerLeave={() => {
        onHoverChange(false);
        onHoverRow?.(null);
      }}
    >
      <div role="grid" aria-label="Runs" aria-rowcount={total === null ? -1 : total + 1} aria-colcount={cols.length + 2} aria-busy={stale} onKeyDown={onKeyDown}>
        <div
          role="row"
          aria-rowindex={1}
          className="sticky top-0 z-10 grid items-center gap-3 bg-background pr-3"
          style={{ height: HEADER_HEIGHT, gridTemplateColumns: template }}
        >
          <span role="columnheader" aria-label="Select" />
          {cols.map((c) => (
            <span key={c.id} role="columnheader" aria-sort={ariaSort(c.id)} className="relative min-w-0">
              {headLabel(c)}
              <ResizeHandle
                label={c.label}
                width={() => scrollRef.current?.querySelector<HTMLElement>(`[data-col="${c.id}"]`)?.getBoundingClientRect().width ?? c.width}
                onResize={(px) => setLayout(resizeColumn(layout, c.id, px))}
                onReset={() => setLayout(resizeColumn(layout, c.id, undefined))}
              />
            </span>
          ))}
          <span role="columnheader" aria-label="Columns" className="flex justify-end">
            <ColumnPicker layout={layout} onChange={setLayout} />
          </span>
        </div>
        <div role="rowgroup" className={cn("relative w-full transition-opacity duration-fill", stale && "opacity-60")} style={{ height: virtualizer.getTotalSize() }}>
          {items.map((vi) => {
            const row = rows[vi.index];
            const key = `${row.agent}/${row.reasoner}`;
            return (
              <RunRow
                key={vi.key}
                row={row}
                index={vi.index}
                start={vi.start - HEADER_HEIGHT}
                measure={virtualizer.measureElement}
                active={vi.index === activeIndex}
                open={row.run_id === openRunId}
                selected={selected.has(row.run_id)}
                fresh={freshIds.has(row.root_execution_id)}
                now={now}
                onActivate={onActivate}
                onOpen={onOpen}
                onOpenFull={onOpenFull}
                onToggleSelect={onToggleSelect}
                onPrefetch={onPrefetch}
                onHoverRow={onHoverRow}
                p95={p95?.get(key) ?? loadedNorms.get(key)}
                cols={cols}
                template={template}
                withDate={withDate}
                href={runHref(row)}
              />
            );
          })}
        </div>
      </div>
      {footer}
    </div>
  );
});

interface RunRowProps {
  row: RunLogRow;
  index: number;
  start: number;
  measure: (el: Element | null) => void;
  active: boolean;
  open: boolean;
  selected: boolean;
  fresh: boolean;
  now: number;
  onActivate: (index: number) => void;
  onOpen: (row: RunLogRow) => void;
  onOpenFull: (row: RunLogRow) => void;
  onToggleSelect: (row: RunLogRow) => void;
  onPrefetch: (row: RunLogRow) => void;
  onHoverRow?: (row: RunLogRow | null) => void;
  p95?: number;
  cols: ColumnDef[];
  template: string;
  withDate: boolean;
  href: string;
}

const RunRow = memo(function RunRow({
  row,
  index,
  start,
  measure,
  active,
  open,
  selected,
  fresh,
  now,
  onActivate,
  onOpen,
  onOpenFull,
  onToggleSelect,
  onPrefetch,
  onHoverRow,
  p95,
  cols,
  template,
  withDate,
  href,
}: RunRowProps) {
  const status = normalizeExecutionStatus(row.status);
  // The run's display status: a succeeded run with blocked calls reads "Succeeded with blocks".
  const shown = runDisplayStatus(row);
  const blocks = isSucceededWithBlocks(shown) ? blockedRunTitle(row.blocked_calls ?? 0) : "";
  const startedMs = new Date(row.started_at).getTime();
  const live = status === "running" || status === "pending" || status === "queued" || status === "waiting" || status === "paused";
  const duration = row.duration_ms ?? (live ? Math.max(0, now - startedMs) : undefined);
  const cause = isFailure(status) ? row.error || row.status_reason || "" : "";
  const lastActive = live && row.last_activity_at ? Date.parse(row.last_activity_at) : undefined;
  const nodes = row.nodes?.length ? row.nodes : [row.agent];

  return (
    <div
      ref={measure}
      role="row"
      aria-rowindex={index + 2}
      aria-selected={open}
      data-index={index}
      data-row-index={index}
      tabIndex={active ? 0 : -1}
      onFocus={() => onActivate(index)}
      onClick={(e) => {
        if ((e.target as HTMLElement).closest("[data-row-control]")) return;
        onActivate(index);
        onOpen(row);
      }}
      onDoubleClick={(e) => {
        if ((e.target as HTMLElement).closest("[data-row-control]")) return;
        onOpenFull(row);
      }}
      onPointerEnter={() => {
        onPrefetch(row);
        onHoverRow?.(row);
      }}
      className={cn(
        "group/row absolute left-0 top-0 grid w-full cursor-default items-center gap-3",
        "rounded-lg pr-3 text-body outline-none",
        "transition-[background-color] duration-fill ease-lang",
        "[@media(hover:hover)]:hover:bg-accent focus-visible:bg-accent focus-visible:shadow-[inset_0_0_0_1.5px_hsl(var(--ring))]",
        open && "bg-press [@media(hover:hover)]:hover:bg-press",
        fresh && "animate-in fade-in-0 duration-fill ease-out",
      )}
      style={{ transform: `translateY(${start}px)`, height: ROW_HEIGHT, gridTemplateColumns: template }}
    >
      <div role="gridcell" className="flex h-full items-center justify-center" data-row-control>
        <label
          className={cn(
            "flex size-9 items-center justify-center transition-opacity duration-fill ease-lang",
            !selected && "opacity-0 group-hover/row:opacity-100 group-focus-within/row:opacity-100 [@media(hover:none)]:opacity-100 group-has-[:checked]/list:opacity-100",
          )}
        >
          <Checkbox checked={selected} onCheckedChange={() => onToggleSelect(row)} aria-label={`Select run ${shortId(row.run_id)}`} tabIndex={-1} />
        </label>
      </div>
      {cols.map((c) => {
        switch (c.id) {
          case "run":
            return (
              <div key={c.id} data-col={index === 0 ? c.id : undefined} role="gridcell" className="flex min-w-0 items-center gap-2" translate="no">
                <span className="inline-flex shrink-0" title={blocks || getStatusLabel(shown)}>
                  <StatusIcon status={shown} className="shrink-0" />
                </span>
                <span className="sr-only">{getStatusLabel(shown)}: </span>
                <Link
                  to={href}
                  data-row-control
                  tabIndex={-1}
                  className="truncate font-medium text-foreground underline-offset-4 [@media(hover:hover)]:hover:underline"
                  title={`Open ${row.reasoner} run`}
                >
                  {row.reasoner}
                </Link>
                <span className="truncate text-meta text-muted-foreground">{row.agent}</span>
              </div>
            );
          case "input":
            return (
              <div key={c.id} data-col={index === 0 ? c.id : undefined} role="gridcell" className="flex min-w-0 items-baseline gap-1.5 font-mono text-meta" translate="no">
                {row.input_key ? (
                  <>
                    <span className="shrink-0 text-muted-foreground">{row.input_key}</span>
                    <span className="truncate text-foreground" title={`${row.input_key} ${row.input_value}`}>
                      {row.input_value}
                    </span>
                  </>
                ) : null}
              </div>
            );
          case "cause":
            return (
              <div key={c.id} data-col={index === 0 ? c.id : undefined} role="gridcell" className="min-w-0">
                {cause ? (
                  <p className={cn("truncate font-mono text-meta", statusTone.error.fg)} title={cause}>
                    {cause}
                  </p>
                ) : lastActive ? (
                  <p className="truncate text-meta tabular-nums text-muted-foreground" title={formatAbsoluteStarted(row.last_activity_at!)}>
                    Active {formatRelativeStarted(lastActive, now, true)}
                  </p>
                ) : live ? (
                  <p className="truncate text-meta text-muted-foreground">{getStatusLabel(status)}</p>
                ) : blocks ? (
                  <p className={cn("truncate text-meta", statusTone.warning.fg)} title={blocks}>
                    {(row.blocked_calls ?? 0).toLocaleString()} {row.blocked_calls === 1 ? "call" : "calls"} blocked by policy
                  </p>
                ) : null}
              </div>
            );
          case "steps":
            return (
              <div
                key={c.id}
                data-col={index === 0 ? c.id : undefined}
                role="gridcell"
                className="flex min-w-0 items-baseline justify-end gap-1 tabular-nums"
                title={`${row.steps} ${row.steps === 1 ? "step" : "steps"}${row.failed_steps ? `, ${row.failed_steps} failed` : ""}${row.active_steps ? `, ${row.active_steps} active` : ""}`}
              >
                {row.failed_steps ? <span className={cn("text-meta", statusTone.error.fg)}>{row.failed_steps}✕</span> : null}
                <span className="text-muted-foreground">{row.steps || ""}</span>
              </div>
            );
          case "nodes":
            return (
              <div key={c.id} data-col={index === 0 ? c.id : undefined} role="gridcell" className="flex min-w-0 items-center gap-0.5" title={nodes.join(", ")}>
                {nodes.slice(0, NODE_MARKS).map((n) => (
                  <NodeAvatar key={n} id={n} size="xs" />
                ))}
                {nodes.length > NODE_MARKS ? <span className="ml-0.5 text-meta tabular-nums text-muted-foreground">+{nodes.length - NODE_MARKS}</span> : null}
                <span className="sr-only">
                  {nodes.length} agent nodes: {nodes.join(", ")}
                </span>
              </div>
            );
          case "started":
            return (
              <div key={c.id} data-col={index === 0 ? c.id : undefined} role="gridcell" className="truncate tabular-nums text-muted-foreground">
                <Tooltip>
                  <TooltipTrigger asChild>
                    <time dateTime={row.started_at}>{formatStartedAt(row.started_at, withDate)}</time>
                  </TooltipTrigger>
                  <TooltipContent side="top" className="text-meta">
                    {formatRelativeStarted(startedMs, now, false)} · {formatAbsoluteStarted(row.started_at)}
                  </TooltipContent>
                </Tooltip>
              </div>
            );
          case "duration":
            return (
              <div key={c.id} data-col={index === 0 ? c.id : undefined} role="gridcell" className="min-w-0">
                {duration != null ? <DurationCell ms={duration} live={live} p95={p95} reasoner={row.reasoner} /> : null}
              </div>
            );
        }
      })}
      <span aria-hidden />
    </div>
  );
});

/**
 * Duration as a short bar plus text. The bar runs to 1.25 × the reasoner's p95 with a tick at p95, so a slow run
 * fills past the tick and turns amber. Live runs show elapsed time and no bar.
 */
function DurationCell({ ms, live, p95, reasoner }: { ms: number; live: boolean; p95?: number; reasoner: string }) {
  const text = formatDuration(ms);
  if (live || !p95 || p95 <= 0) {
    return <span className="block text-right tabular-nums text-muted-foreground">{text}</span>;
  }
  const fill = Math.min(1, ms / (p95 * 1.25));
  const slow = ms > p95;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className="flex items-center justify-end gap-2">
          <span aria-hidden className="relative h-1.5 w-10 shrink-0 overflow-hidden rounded-full bg-foreground/10">
            <span
              className={cn("absolute inset-y-0 left-0 rounded-full", slow ? "bg-status-warning-fill" : "bg-foreground/35")}
              style={{ width: `${(fill * 100).toFixed(1)}%` }}
            />
            <span className="absolute inset-y-0 w-px bg-background" style={{ left: "80%" }} />
          </span>
          <span className={cn("w-12 text-right tabular-nums", slow ? "font-medium text-foreground" : "text-muted-foreground")}>
            {text}
            {slow ? <span className="sr-only">, over {reasoner} p95</span> : null}
          </span>
        </span>
      </TooltipTrigger>
      <TooltipContent side="left" className="text-meta">
        {reasoner} p95 {formatDuration(p95)}
      </TooltipContent>
    </Tooltip>
  );
}

/**
 * The drag edge on a column header. Drag to set the width; double-click puts the default back. Arrow keys nudge it
 * by 16 px for keyboard use.
 */
function ResizeHandle({ label, width, onResize, onReset }: { label: string; width: () => number; onResize: (px: number) => void; onReset: () => void }) {
  const drag = useRef<{ x: number; w: number } | null>(null);
  const [live, setLive] = useState<number | null>(null);
  const onPointerDown = (e: ReactPointerEvent<HTMLSpanElement>) => {
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, w: width() };
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLSpanElement>) => {
    if (!drag.current) return;
    const w = drag.current.w + e.clientX - drag.current.x;
    setLive(w);
    onResize(w);
  };
  const end = () => {
    drag.current = null;
    setLive(null);
  };
  return (
    <span
      role="separator"
      aria-orientation="vertical"
      aria-label={`Resize ${label}`}
      aria-valuenow={live ?? undefined}
      tabIndex={0}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={end}
      onPointerCancel={end}
      onDoubleClick={onReset}
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          onResize(width() + (e.key === "ArrowRight" ? 16 : -16));
        }
      }}
      className="group/resize absolute -right-2.5 top-0 z-[1] flex h-full w-4 cursor-col-resize touch-none justify-center outline-none"
    >
      <span
        aria-hidden
        className="h-full w-px bg-line-strong opacity-0 transition-opacity duration-fill ease-lang group-hover/resize:opacity-100 group-focus-visible/resize:opacity-100"
      />
    </span>
  );
}

/** Which columns show and in what order. Run stays first and always shows. */
function ColumnPicker({ layout, onChange }: { layout: ColumnLayout; onChange: (l: ColumnLayout) => void }) {
  const changed = JSON.stringify(layout) !== JSON.stringify(DEFAULT_LAYOUT);
  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          aria-label="Columns"
          title="Columns"
          className="flex size-7 items-center justify-center rounded-md text-muted-foreground [@media(hover:hover)]:hover:bg-accent [@media(hover:hover)]:hover:text-foreground"
        >
          <Columns3 className="size-3.5" aria-hidden />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-60 p-1">
        <ul className="flex flex-col" aria-label="Columns">
          {layout.order.map((id, i) => {
            const c = COLUMN_DEFS.find((d) => d.id === id)!;
            const on = !layout.hidden.includes(id);
            return (
              <li key={id} className="group/col flex h-8 items-center gap-1 rounded-lg pr-1 [@media(hover:hover)]:hover:bg-accent">
                <button
                  type="button"
                  aria-pressed={on}
                  aria-disabled={c.fixed || undefined}
                  title={c.fixed ? "Always shown" : undefined}
                  onClick={() => onChange(toggleColumn(layout, id))}
                  className="flex h-full min-w-0 flex-1 items-center gap-2 px-2 text-left text-body"
                >
                  <span
                    aria-hidden
                    className={cn(
                      "flex size-3.5 shrink-0 items-center justify-center rounded border border-line-strong",
                      on && "border-primary bg-primary text-primary-foreground",
                      c.fixed && "opacity-50",
                    )}
                  >
                    {on ? <Check className="size-3" strokeWidth={3} /> : null}
                  </span>
                  <span className="truncate">{c.label}</span>
                </button>
                {c.fixed ? null : (
                  <>
                    <button
                      type="button"
                      aria-label={`Move ${c.label} earlier`}
                      aria-disabled={i <= 1 || undefined}
                      onClick={() => onChange(moveColumn(layout, id, -1))}
                      className="flex size-6 items-center justify-center rounded-md text-muted-foreground aria-disabled:opacity-30 [@media(hover:hover)]:hover:text-foreground"
                    >
                      <ArrowUp className="size-3.5" aria-hidden />
                    </button>
                    <button
                      type="button"
                      aria-label={`Move ${c.label} later`}
                      aria-disabled={i >= layout.order.length - 1 || undefined}
                      onClick={() => onChange(moveColumn(layout, id, 1))}
                      className="flex size-6 items-center justify-center rounded-md text-muted-foreground aria-disabled:opacity-30 [@media(hover:hover)]:hover:text-foreground"
                    >
                      <ArrowDown className="size-3.5" aria-hidden />
                    </button>
                  </>
                )}
              </li>
            );
          })}
        </ul>
        <div className="mt-1 flex items-center justify-between border-t border-border px-2 pt-1 text-meta text-muted-foreground">
          <span>Drag an edge to resize</span>
          <button
            type="button"
            aria-disabled={!changed || undefined}
            onClick={() => changed && onChange(DEFAULT_LAYOUT)}
            className="h-7 rounded-md px-1.5 aria-disabled:opacity-40 [@media(hover:hover)]:hover:text-foreground"
          >
            Reset
          </button>
        </div>
      </PopoverContent>
    </Popover>
  );
}
