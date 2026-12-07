import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { useInfiniteQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Link } from "react-router";
import { Check, ChevronDown, GanttChart, ScrollText, Search, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { ErrorState, SkelRows } from "@/components/kit/Kit";
import { fetchRunLogLines, type RunLogLine } from "@/services/runLogApi";
import { LOG_LEVELS, logLevel, type LogLevel } from "@/pages/agentNodes/nodeModel";
import { formatLogOffset, type TraceModel } from "./traceModel";
import { logsHref } from "@/pages/fleetLogs/logsQuery";

/*
 * The whole run's logs in one monospace list: every call's lines interleaved in time order, each with its offset
 * from the run's start, level, agent node and call. Filters (level, agent node, text) run in the browser over the
 * lines read so far; a run with more than one page loads the next as the list nears its end. A click selects the
 * line's call, the same selection the waterfall and the call panel show, and stays on Logs; "Show in timeline"
 * (the row's button, or T) switches to the Timeline with that call selected.
 */

const ROW = 24;
const LIVE_MS = 4_000;

const LEVEL_INK: Record<LogLevel, string> = {
  error: "text-status-error",
  warn: "text-status-warning",
  info: "text-muted-foreground",
  debug: "text-faint",
};

type Line = RunLogLine & { lvl: LogLevel; atMs: number };

export function RunLogView({
  runId,
  model,
  live,
  selectedId,
  onSelect,
  onShowInTimeline,
}: {
  runId: string;
  /** Switch to the Timeline with this call selected. */
  onShowInTimeline: (executionId: string) => void;
  model: TraceModel;
  /** The run is still going: read new lines every few seconds. */
  live: boolean;
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  const [level, setLevel] = useState<LogLevel | "all">("all");
  const [node, setNode] = useState<string | null>(null);
  const [query, setQuery] = useState("");

  const pages = useInfiniteQuery({
    queryKey: ["run-log-lines", runId],
    queryFn: ({ pageParam, signal }) => fetchRunLogLines(runId, pageParam, signal),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (last) => last.next_cursor,
    refetchInterval: live ? LIVE_MS : false,
    retry: false,
    staleTime: 10_000,
  });

  const all: Line[] = useMemo(
    () => (pages.data?.pages ?? []).flatMap((p) => p.lines.map((l) => ({ ...l, lvl: logLevel(l.level), atMs: Date.parse(l.at) }))),
    [pages.data],
  );
  const counts = useMemo(() => {
    const c: Record<LogLevel, number> = { error: 0, warn: 0, info: 0, debug: 0 };
    for (const l of all) c[l.lvl] += 1;
    return c;
  }, [all]);
  const nodes = useMemo(() => {
    const m = new Map<string, number>();
    for (const l of all) m.set(l.agent_node_id, (m.get(l.agent_node_id) ?? 0) + 1);
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  }, [all]);
  const lines = useMemo(() => {
    const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return all.filter(
      (l) =>
        (level === "all" || l.lvl === level) &&
        (!node || l.agent_node_id === node) &&
        (words.length === 0 || words.every((w) => `${l.message} ${l.reasoner ?? ""} ${l.agent_node_id}`.toLowerCase().includes(w))),
    );
  }, [all, level, node, query]);
  const filtered = level !== "all" || node !== null || query.trim() !== "";

  const scroller = useRef<HTMLDivElement>(null);
  const v = useVirtualizer({ count: lines.length, getScrollElement: () => scroller.current, estimateSize: () => ROW, overscan: 24 });
  const items = v.getVirtualItems();
  const lastItem = items[items.length - 1];
  useEffect(() => {
    if (lastItem && lastItem.index >= lines.length - 40 && pages.hasNextPage && !pages.isFetchingNextPage) void pages.fetchNextPage();
  }, [lastItem, lines.length, pages]);

  const [active, setActive] = useState(0);
  const pick = (i: number) => {
    const n = Math.max(0, Math.min(lines.length - 1, i));
    setActive(n);
    v.scrollToIndex(n, { align: "auto" });
    const l = lines[n];
    if (l && model.byId.has(l.execution_id)) onSelect(l.execution_id);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step: Record<string, number> = { ArrowDown: 1, j: 1, ArrowUp: -1, k: -1, PageDown: 20, PageUp: -20 };
    if (e.key in step) {
      e.preventDefault();
      pick(active + step[e.key]);
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      pick(e.key === "Home" ? 0 : lines.length - 1);
    } else if ((e.key === "t" || e.key === "T") && !e.metaKey && !e.ctrlKey && !e.altKey) {
      const l = lines[active];
      if (l && model.byId.has(l.execution_id)) {
        e.preventDefault();
        onShowInTimeline(l.execution_id);
      }
    }
  };
  // The run's own window, a minute either side, so the explorer opens on exactly these lines.
  const explorerHref = logsHref({
    run: runId,
    range: "custom",
    from: new Date(Math.floor(model.startMs / 60_000) * 60_000 - 60_000).toISOString(),
    to: new Date(Math.ceil(Math.max(model.endMs, live ? Date.now() : 0) / 60_000) * 60_000 + 60_000).toISOString(),
  });

  const toolbar = (
    <div className="mb-2 flex min-w-0 shrink-0 flex-wrap items-center gap-2">
      <SegmentedControl
        size="sm"
        value={level}
        onValueChange={(l) => setLevel(l as LogLevel | "all")}
        options={[
          { value: "all", label: "All" },
          ...LOG_LEVELS.map((l) => ({ value: l, label: `${l[0].toUpperCase()}${l.slice(1)}${counts[l] ? ` ${counts[l].toLocaleString()}` : ""}` })),
        ]}
      />
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <button type="button" className={cn("af-btn", node && "bg-press")} data-size="sm" aria-label="Filter by agent node">
            {node ? <NodeAvatar id={node} size="xs" /> : null}
            <span className="max-w-40 truncate">{node ?? "All agent nodes"}</span>
            <ChevronDown aria-hidden />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start" className="w-64">
          <DropdownMenuItem className="gap-2" onSelect={() => setNode(null)}>
            <Check className={cn("size-3.5", node && "invisible")} aria-hidden />
            All agent nodes
            <span className="af-figure ml-auto text-meta text-muted-foreground">{all.length.toLocaleString()}</span>
          </DropdownMenuItem>
          {nodes.map(([id, n]) => (
            <DropdownMenuItem key={id} className="gap-2" onSelect={() => setNode(id)}>
              <Check className={cn("size-3.5", node !== id && "invisible")} aria-hidden />
              <NodeAvatar id={id} size="xs" />
              <span className="min-w-0 truncate">{id}</span>
              <span className="af-figure ml-auto text-meta text-muted-foreground">{n.toLocaleString()}</span>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
      <label className="relative flex h-8 min-w-[7rem] max-w-[16rem] flex-1 basis-[8rem] items-center">
        <Search className="pointer-events-none absolute left-2.5 size-3.5 text-muted-foreground" aria-hidden />
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") setQuery("");
          }}
          placeholder="Find in logs"
          aria-label="Find in the run's logs"
          className="h-8 w-full rounded-full bg-field pl-8 pr-7 text-body text-foreground outline-none placeholder:text-muted-foreground"
        />
        {query ? (
          <button type="button" aria-label="Clear the search" onClick={() => setQuery("")} className="absolute right-1.5 grid size-5 place-items-center rounded-full text-muted-foreground hover:bg-press">
            <X className="size-3" aria-hidden />
          </button>
        ) : null}
      </label>
      <span className="flex-1" />
      <span className="af-figure text-meta text-muted-foreground" role="status">
        {filtered ? `${lines.length.toLocaleString()} of ` : ""}
        {all.length.toLocaleString()}
        {pages.hasNextPage ? "+" : ""} lines
      </span>
      <Link to={explorerHref} className="af-btn" data-size="sm" aria-label="Open in Logs" title="Open in Logs">
        <ScrollText aria-hidden />
      </Link>
    </div>
  );

  let body;
  if (pages.isError) {
    body = <ErrorState title="Logs didn't load" reason={(pages.error as Error).message} onRetry={() => void pages.refetch()} />;
  } else if (pages.isLoading) {
    body = <SkelRows count={8} label="Loading the run's logs" />;
  } else if (all.length === 0) {
    body = <p className="m-0 px-2 py-6 text-body text-muted-foreground">No logs for this run.</p>;
  } else if (lines.length === 0) {
    body = (
      <div className="flex flex-col items-start gap-2 px-2 py-6">
        <p className="m-0 text-body text-muted-foreground">No lines match.</p>
        <button
          type="button"
          className="af-btn"
          data-variant="quiet"
          data-size="sm"
          onClick={() => {
            setLevel("all");
            setNode(null);
            setQuery("");
          }}
        >
          Clear filters
        </button>
      </div>
    );
  } else {
    body = (
      <div
        ref={scroller}
        role="listbox"
        aria-label={`Run logs, ${lines.length} lines`}
        aria-activedescendant={`run-log-${active}`}
        tabIndex={0}
        onKeyDown={onKeyDown}
        className="group/log relative min-h-0 flex-1 overflow-auto rounded-panel bg-well py-1 font-mono text-meta outline-none [overscroll-behavior:contain] focus-visible:[&_[data-active]]:shadow-[inset_0_0_0_1.5px_hsl(var(--ring))]"
      >
        <div style={{ height: v.getTotalSize(), position: "relative" }}>
          {items.map((it) => {
            const l = lines[it.index];
            const mine = l.execution_id === selectedId;
            return (
              <div
                key={l.event_id}
                id={`run-log-${it.index}`}
                role="option"
                aria-selected={mine}
                data-active={it.index === active || undefined}
                onClick={() => pick(it.index)}
                className={cn(
                  "group/line absolute inset-x-0 grid cursor-default select-none grid-cols-[5.5rem_3rem_minmax(0,11rem)_minmax(0,1fr)_1.5rem] items-center gap-x-3 px-2",
                  mine ? "bg-press" : "hover:bg-accent",
                )}
                style={{ top: it.start, height: ROW }}
              >
                <span className="af-figure text-right text-muted-foreground" title={new Date(l.atMs).toISOString()}>
                  {formatLogOffset(l.atMs - model.startMs)}
                </span>
                <span className={cn("uppercase", LEVEL_INK[l.lvl])}>{l.lvl}</span>
                <span className="flex min-w-0 items-center gap-1.5 font-sans" title={`${l.reasoner ?? ""} on ${l.agent_node_id}`}>
                  <NodeAvatar id={l.agent_node_id} size="xs" />
                  <span className="min-w-0 truncate text-foreground" translate="no">
                    {l.reasoner || l.agent_node_id}
                  </span>
                </span>
                <span className={cn("truncate", l.lvl === "error" ? "text-status-error" : "text-foreground")} title={l.message}>
                  {l.message}
                </span>
                {model.byId.has(l.execution_id) ? (
                  <button
                    type="button"
                    tabIndex={-1}
                    aria-label="Show in timeline (T)"
                    title="Show in timeline (T)"
                    onClick={(e) => {
                      e.stopPropagation();
                      onShowInTimeline(l.execution_id);
                    }}
                    className={cn(
                      "af-icon-btn !size-6 opacity-0 [@media(hover:hover)]:group-hover/line:opacity-100",
                      it.index === active && "group-focus-within/log:opacity-100",
                    )}
                  >
                    <GanttChart className="size-3.5" aria-hidden />
                  </button>
                ) : (
                  <span />
                )}
              </div>
            );
          })}
        </div>
      </div>
    );
  }

  return (
    <div className="flex min-h-[22rem] min-w-0 flex-1 flex-col">
      {toolbar}
      {body}
    </div>
  );
}
