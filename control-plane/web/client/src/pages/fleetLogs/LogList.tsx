import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { Link, useNavigate } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Check, ChevronRight, Copy, ExternalLink, GanttChart, ListTree } from "lucide-react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { cn } from "@/lib/utils";
import { logLevel } from "@/pages/agentNodes/nodeModel";
import { fetchLogContext, type LogLine } from "@/services/logsApi";
import { flattenAttributes, formatAge, formatLineTime, type Density, type LogsQuery } from "./logsQuery";
import { LEVEL_INK, LevelMark } from "./LogLevel";

const ROW: Record<Density, number> = { comfortable: 24, compact: 20 };

export interface LogListHandle {
  scrollToTop: () => void;
  focus: () => void;
}

interface LogListProps {
  lines: LogLine[];
  query: LogsQuery;
  /** Show the date in the time column (the window spans days). */
  withDate: boolean;
  now: number;
  /** Lines below this index are new from the tail: tinted for a moment. */
  freshIds: Set<number>;
  onChange: (q: LogsQuery) => void;
  /** The list scrolled near its end: read the next page. */
  onNearEnd: () => void;
  /** The list left (false) or reached (true) its top: the tail inserts only at the top. */
  onAtTop: (atTop: boolean) => void;
  footer?: ReactNode;
}

function runHref(l: LogLine, timeline: boolean): string | null {
  if (!l.run_id) return null;
  return timeline ? `/runs/${encodeURIComponent(l.run_id)}?step=${encodeURIComponent(l.execution_id)}` : `/runs/${encodeURIComponent(l.run_id)}`;
}

/**
 * The fleet's lines, newest first, one per row in monospace. A click opens the line in place: its fields, links to
 * its run and call, and the lines around it. The open line is in the URL (?line=), so it is a permalink.
 */
export const LogList = forwardRef<LogListHandle, LogListProps>(function LogList(
  { lines, query, withDate, now, freshIds, onChange, onNearEnd, onAtTop, footer },
  ref,
) {
  const navigate = useNavigate();
  const scroller = useRef<HTMLDivElement>(null);
  const row = ROW[query.density];
  const openIndex = query.line ? lines.findIndex((l) => l.event_id === query.line) : -1;
  const [active, setActive] = useState(Math.max(0, openIndex));
  const [contextFor, setContextFor] = useState<number | null>(null);

  const v = useVirtualizer({
    count: lines.length,
    getScrollElement: () => scroller.current,
    estimateSize: (i) => (i === openIndex ? row + 320 : row),
    overscan: 20,
    getItemKey: (i) => lines[i]?.event_id ?? i,
  });
  const items = v.getVirtualItems();
  const last = items[items.length - 1];
  useEffect(() => {
    if (last && last.index >= lines.length - 60) onNearEnd();
  }, [last, lines.length, onNearEnd]);

  // A permalink opens scrolled to its line, once.
  const scrolledTo = useRef<number | null>(null);
  useEffect(() => {
    if (openIndex >= 0 && scrolledTo.current !== query.line) {
      scrolledTo.current = query.line ?? null;
      setActive(openIndex);
      v.scrollToIndex(openIndex, { align: "start" });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openIndex, query.line]);

  // Wrapping changes every row's height.
  useEffect(() => v.measure(), [query.wrap, query.density, v]);

  useImperativeHandle(ref, () => ({
    scrollToTop: () => scroller.current?.scrollTo({ top: 0 }),
    focus: () => scroller.current?.focus(),
  }));

  const toggle = (l: LogLine, withContext = false) => {
    const open = query.line === l.event_id && !withContext;
    onChange({ ...query, line: open ? undefined : l.event_id });
    setContextFor(withContext ? l.event_id : null);
  };
  const pick = (i: number) => {
    const n = Math.max(0, Math.min(lines.length - 1, i));
    setActive(n);
    v.scrollToIndex(n, { align: "auto" });
  };
  const onKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    const step: Record<string, number> = { ArrowDown: 1, j: 1, ArrowUp: -1, k: -1, PageDown: 20, PageUp: -20 };
    const l = lines[active];
    if (e.key in step) {
      e.preventDefault();
      pick(active + step[e.key]);
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      pick(e.key === "Home" ? 0 : lines.length - 1);
    } else if ((e.key === "Enter" || e.key === " ") && l) {
      e.preventDefault();
      toggle(l);
    } else if (e.key === "Escape" && query.line) {
      onChange({ ...query, line: undefined });
    } else if ((e.key === "o" || e.key === "t") && l && !e.metaKey && !e.ctrlKey) {
      const href = runHref(l, e.key === "t");
      if (href) {
        e.preventDefault();
        navigate(href);
      }
    } else if (e.key === "c" && l && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      toggle(l, true);
    }
  };

  const gridCols = withDate ? "grid-cols-[10.5rem_3.25rem_minmax(0,13rem)_minmax(0,1fr)]" : "grid-cols-[6.5rem_3.25rem_minmax(0,13rem)_minmax(0,1fr)]";

  return (
    <div
      ref={scroller}
      role="listbox"
      aria-label={`Log lines, ${lines.length.toLocaleString()} loaded`}
      aria-activedescendant={lines[active] ? `log-line-${lines[active].event_id}` : undefined}
      tabIndex={0}
      onKeyDown={onKeyDown}
      onScroll={(e) => onAtTop(e.currentTarget.scrollTop < 8)}
      className="relative min-h-0 flex-1 overflow-auto rounded-panel bg-well py-1 font-mono text-meta outline-none [overscroll-behavior:contain] focus-visible:[&_[data-active]]:shadow-[inset_0_0_0_1.5px_hsl(var(--ring))]"
    >
      <div style={{ height: v.getTotalSize() + (footer ? 48 : 0), position: "relative" }}>
        {items.map((it) => {
          const l = lines[it.index];
          const lvl = logLevel(l.level);
          const at = Date.parse(l.at);
          const open = l.event_id === query.line;
          return (
            <div
              key={it.key}
              data-index={it.index}
              ref={v.measureElement}
              className="absolute inset-x-0"
              style={{ transform: `translateY(${it.start}px)` }}
            >
              <div
                id={`log-line-${l.event_id}`}
                role="option"
                aria-selected={open}
                aria-expanded={open}
                data-active={it.index === active || undefined}
                onClick={() => {
                  setActive(it.index);
                  toggle(l);
                }}
                className={cn(
                  "grid cursor-default select-none items-start gap-x-3 px-2",
                  gridCols,
                  open ? "bg-press" : "[@media(hover:hover)]:hover:bg-accent",
                  "transition-[background-color] duration-fill ease-lang",
                  freshIds.has(l.event_id) && !open && "bg-accent",
                  lvl === "error" && !open && "shadow-[inset_2px_0_0_hsl(var(--status-error-fill))]",
                  lvl === "warn" && !open && "shadow-[inset_2px_0_0_hsl(var(--status-warning-fill))]",
                )}
                style={{ minHeight: row, paddingTop: (row - 16) / 2, paddingBottom: (row - 16) / 2 }}
              >
                <span className="af-figure whitespace-nowrap leading-4 text-muted-foreground" title={`${new Date(at).toISOString()} · ${formatAge(at, now)}`}>
                  {formatLineTime(at, withDate)}
                </span>
                <span className={cn("flex items-center gap-1.5 uppercase leading-4", LEVEL_INK[lvl])}>
                  <LevelMark level={lvl} />
                  {lvl === "error" ? "err" : lvl}
                </span>
                <span className="flex min-w-0 items-center gap-1.5 font-sans leading-4" title={`${l.reasoner ?? ""} on ${l.agent_node_id}`}>
                  <NodeAvatar id={l.agent_node_id} size="xs" />
                  <span className="min-w-0 truncate text-foreground" translate="no">
                    {l.reasoner || l.agent_node_id}
                  </span>
                </span>
                <span
                  className={cn("min-w-0 leading-4", query.wrap ? "whitespace-pre-wrap break-words" : "truncate", lvl === "error" ? "text-status-error" : "text-foreground")}
                  title={query.wrap ? undefined : l.message}
                >
                  {l.message}
                </span>
              </div>
              {open ? <LineDetail line={l} query={query} onChange={onChange} contextOpen={contextFor === l.event_id} onContext={(o) => setContextFor(o ? l.event_id : null)} /> : null}
            </div>
          );
        })}
        {footer ? (
          <div className="absolute inset-x-0 flex h-12 items-center justify-center font-sans" style={{ top: v.getTotalSize() }}>
            {footer}
          </div>
        ) : null}
      </div>
    </div>
  );
});

/* ── The open line ──────────────────────────────────────────────────── */

function CopyButton({ value, label }: { value: string; label: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="af-icon-btn !size-6 opacity-0 focus-visible:opacity-100 group-hover/field:opacity-100"
      aria-label={`Copy ${label}`}
      title={`Copy ${label}`}
      onClick={(e) => {
        e.stopPropagation();
        void navigator.clipboard?.writeText(value).then(() => {
          setDone(true);
          window.setTimeout(() => setDone(false), 1200);
        });
      }}
    >
      {done ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
    </button>
  );
}

type FieldFilter = Partial<Pick<LogsQuery, "node" | "reasoner" | "level" | "run" | "execution">>;

function LineDetail({
  line,
  query,
  onChange,
  contextOpen,
  onContext,
}: {
  line: LogLine;
  query: LogsQuery;
  onChange: (q: LogsQuery) => void;
  contextOpen: boolean;
  onContext: (open: boolean) => void;
}) {
  const lvl = logLevel(line.level);
  const add = (f: FieldFilter) => {
    const next: LogsQuery = { ...query, line: line.event_id };
    if (f.node) next.node = Array.from(new Set([...query.node, ...f.node]));
    if (f.reasoner) next.reasoner = Array.from(new Set([...query.reasoner, ...f.reasoner]));
    if (f.level) next.level = Array.from(new Set([...query.level, ...f.level]));
    if (f.run) next.run = f.run;
    if (f.execution) next.execution = f.execution;
    onChange(next);
  };
  const fields: { key: string; value: string; filter?: FieldFilter }[] = [
    { key: "time", value: line.at },
    { key: "level", value: line.level, filter: { level: [lvl] } },
    { key: "node", value: line.agent_node_id, filter: { node: [line.agent_node_id] } },
    ...(line.reasoner ? [{ key: "reasoner", value: line.reasoner, filter: { reasoner: [line.reasoner] } }] : []),
    ...(line.run_id ? [{ key: "run", value: line.run_id, filter: { run: line.run_id } }] : []),
    { key: "execution", value: line.execution_id, filter: { execution: line.execution_id } },
    ...(line.parent_execution_id ? [{ key: "parent", value: line.parent_execution_id }] : []),
    { key: "source", value: line.source },
    ...(line.event_type ? [{ key: "event_type", value: line.event_type }] : []),
    ...(line.error_category ? [{ key: "error_category", value: line.error_category }] : []),
    ...(line.attempt != null ? [{ key: "attempt", value: String(line.attempt) }] : []),
    ...(line.span_id ? [{ key: "span", value: line.span_id }] : []),
    ...(line.step_id ? [{ key: "step", value: line.step_id }] : []),
    ...(line.sdk_language ? [{ key: "sdk", value: line.sdk_language }] : []),
    { key: "event_id", value: String(line.event_id) },
  ];
  const attrs = flattenAttributes(line.attributes);
  const runLink = runHref(line, false);
  const timelineLink = runHref(line, true);

  return (
    <div className="mx-2 mb-2 mt-0.5 cursor-auto select-text rounded-panel bg-card px-3 py-2.5 font-sans shadow-[inset_0_0_0_1px_hsl(var(--rule))]" onClick={(e) => e.stopPropagation()}>
      <p className={cn("m-0 mb-2 whitespace-pre-wrap break-words font-mono text-meta", lvl === "error" ? "text-status-error" : "text-foreground")}>{line.message}</p>
      <div className="mb-2 flex flex-wrap items-center gap-1">
        {runLink ? (
          <Link to={runLink} className="af-btn" data-size="sm">
            <ExternalLink aria-hidden />
            Open run
          </Link>
        ) : null}
        {timelineLink ? (
          <Link to={timelineLink} className="af-btn" data-size="sm" title="Run page, this call selected (T)">
            <GanttChart aria-hidden />
            Show in timeline
          </Link>
        ) : null}
        <button type="button" className={cn("af-btn", contextOpen && "bg-press")} data-size="sm" aria-pressed={contextOpen} onClick={() => onContext(!contextOpen)} title="Lines around this one (C)">
          <ListTree aria-hidden />
          Show context
        </button>
      </div>
      <dl className="m-0 grid grid-cols-[8rem_minmax(0,1fr)] gap-x-3 font-mono text-meta">
        {[...fields, ...attrs.map((a) => ({ key: `attributes.${a.key}`, value: a.value, filter: undefined }))].map((f) => (
          <div key={f.key} className="group/field contents">
            <dt className="truncate py-0.5 text-muted-foreground" title={f.key}>
              {f.key}
            </dt>
            <dd className="m-0 flex min-w-0 items-center gap-1 py-0.5">
              {f.filter ? (
                <button type="button" className="min-w-0 truncate text-left text-foreground underline-offset-2 hover:underline" title={`Filter to ${f.key}:${f.value}`} onClick={() => add(f.filter!)}>
                  {f.value}
                </button>
              ) : (
                <span className="min-w-0 truncate text-foreground" title={f.value}>
                  {f.value}
                </span>
              )}
              <CopyButton value={f.value} label={f.key} />
            </dd>
          </div>
        ))}
      </dl>
      {contextOpen ? <ContextLines line={line} /> : null}
    </div>
  );
}

const CONTEXT_N = 20;

function ContextLines({ line }: { line: LogLine }) {
  const [scope, setScope] = useState<"execution" | "node">("execution");
  const q = useQuery({
    queryKey: ["log-context", line.event_id, scope],
    queryFn: ({ signal }) => fetchLogContext(line.event_id, scope, CONTEXT_N, signal),
    staleTime: 60_000,
    retry: false,
  });
  const rows = useMemo(() => (q.data ? [...q.data.before, q.data.line, ...q.data.after] : []), [q.data]);
  const first = rows.length ? Date.parse(rows[0].at) : 0;
  return (
    <section aria-label="Lines around this one" className="mt-3">
      <div className="mb-1.5 flex items-center gap-2">
        <h3 className="af-label m-0">Context</h3>
        <SegmentedControl
          size="sm"
          value={scope}
          onValueChange={(v) => setScope(v as "execution" | "node")}
          options={[
            { value: "execution", label: "This call" },
            { value: "node", label: "This node" },
          ]}
        />
        <span className="text-meta text-muted-foreground">±{CONTEXT_N} lines</span>
      </div>
      {q.isLoading ? (
        <p className="m-0 text-meta text-muted-foreground">Reading…</p>
      ) : q.isError ? (
        <p className="m-0 text-meta text-status-error">{(q.error as Error).message}</p>
      ) : (
        <ol className="m-0 list-none rounded-lg bg-well p-1 font-mono text-meta">
          {rows.map((l) => {
            const anchor = l.event_id === line.event_id;
            const lv = logLevel(l.level);
            return (
              <li key={l.event_id} className={cn("grid grid-cols-[5rem_3.25rem_minmax(0,9rem)_minmax(0,1fr)] gap-x-3 rounded px-1.5 py-px", anchor && "bg-press")}>
                <span className="af-figure text-muted-foreground" title={l.at}>
                  +{((Date.parse(l.at) - first) / 1000).toFixed(3)}s
                </span>
                <span className={cn("flex items-center gap-1.5 uppercase", LEVEL_INK[lv])}>
                  <LevelMark level={lv} />
                  {lv === "error" ? "err" : lv}
                </span>
                <span className="flex min-w-0 items-center gap-1.5 font-sans">
                  <NodeAvatar id={l.agent_node_id} size="xs" />
                  <span className="truncate">{l.reasoner || l.agent_node_id}</span>
                </span>
                <span className={cn("truncate", anchor ? "font-medium text-foreground" : "text-foreground")} title={l.message}>
                  {anchor ? <ChevronRight className="-ml-0.5 mr-0.5 inline size-3 align-[-2px]" aria-label="This line" /> : null}
                  {l.message}
                </span>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
