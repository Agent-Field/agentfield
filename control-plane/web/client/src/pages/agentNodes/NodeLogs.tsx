import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowUpRight, Radio, Search, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { Hint, Section } from "@/components/kit/Kit";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { fetchNodeLogsText, NodeLogsError, parseNodeLogsNDJSON } from "@/services/api";
import { getNodeLogLines, type NodeLogLine } from "@/services/nodeProfileApi";
import { bucketLabel } from "@/components/kit/timeLabels";
import { logsHref } from "@/pages/fleetLogs/logsQuery";
import { LOG_LEVELS, levelQuery, logLevel, type LogLevel } from "./nodeModel";

/*
 * The node's logs in one monospace viewer. "Runs" are the structured lines the node emitted inside runs, read from
 * the control plane for the charts' window (or the picked bucket), newest first, each linking to its run. "Process"
 * is the node's own stdout/stderr through the log proxy; most nodes don't serve it, and the viewer says so plainly.
 */

const ROW = 22;
const PAGE = 200;
const LIVE_MS = 5_000;

type Source = "runs" | "process";
type Line = { key: string; at: string; level: LogLevel; tag: string; message: string; run?: string };

const LEVEL_INK: Record<LogLevel, string> = {
  error: "text-status-error",
  warn: "text-status-warning",
  info: "text-muted-foreground",
  debug: "text-faint",
};

function hms(iso: string, withDay: boolean): string {
  const d = new Date(iso);
  const t = d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit", timeZone: "UTC" });
  return withDay ? `${d.toLocaleDateString("en-US", { month: "short", day: "2-digit", timeZone: "UTC" })} ${t}` : t;
}

function fromRunLine(l: NodeLogLine): Line {
  return { key: String(l.event_id), at: l.at, level: logLevel(l.level), tag: l.reasoner || l.source, message: l.message, run: l.run_id || undefined };
}

export type LogRange = { from: string; to: string; bucketSeconds: number; picked: boolean };

export function NodeLogs({ nodeId, range, onClearPick }: { nodeId: string; range: LogRange; onClearPick: () => void }) {
  const [source, setSource] = useState<Source>("runs");
  const [level, setLevel] = useState<LogLevel | "all">("all");
  const [draft, setDraft] = useState("");
  const [search, setSearch] = useState("");
  const [live, setLive] = useState(false);
  useEffect(() => {
    const t = window.setTimeout(() => setSearch(draft), 250);
    return () => window.clearTimeout(t);
  }, [draft]);
  // Live tail only makes sense when the range reaches now.
  const canLive = !range.picked && Date.parse(range.to) >= Date.now() - 60_000;

  const runs = useInfiniteQuery({
    queryKey: ["node-log-lines", nodeId, range.from, range.to, level, search],
    queryFn: ({ pageParam, signal }) =>
      getNodeLogLines(nodeId, { from: range.from, to: range.to, levels: levelQuery(level), search, before: pageParam, limit: PAGE }, signal),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (last) => last.next_cursor,
    enabled: source === "runs",
    refetchInterval: live && canLive && source === "runs" ? LIVE_MS : false,
    retry: false,
    staleTime: 15_000,
  });
  const proc = useQuery({
    queryKey: ["node-process-logs", nodeId],
    queryFn: async ({ signal }) => parseNodeLogsNDJSON(await fetchNodeLogsText(nodeId, { tail_lines: "500" }, { signal })),
    enabled: source === "process",
    refetchInterval: live && source === "process" ? LIVE_MS : false,
    retry: false,
  });

  const lines: Line[] = useMemo(() => {
    if (source === "runs") return (runs.data?.pages ?? []).flatMap((p) => p.lines.map(fromRunLine));
    const t = search.trim().toLowerCase();
    return (proc.data ?? [])
      .map((e) => ({ key: String(e.seq), at: e.ts, level: logLevel(e.level ?? (e.stream === "stderr" ? "warn" : "info")), tag: e.source || e.stream, message: e.line }))
      .filter((l) => (level === "all" || l.level === level) && (!t || l.message.toLowerCase().includes(t)))
      .reverse();
  }, [source, runs.data, proc.data, level, search]);

  const scroller = useRef<HTMLDivElement>(null);
  const v = useVirtualizer({ count: lines.length, getScrollElement: () => scroller.current, estimateSize: () => ROW, overscan: 20 });
  const items = v.getVirtualItems();
  const last = items[items.length - 1];
  useEffect(() => {
    if (source === "runs" && last && last.index >= lines.length - 20 && runs.hasNextPage && !runs.isFetchingNextPage) void runs.fetchNextPage();
  }, [source, last, lines.length, runs]);

  const loading = source === "runs" ? runs.isLoading : proc.isLoading;
  const error = source === "runs" ? (runs.error as Error | null) : (proc.error as Error | null);
  const more = source === "runs" && runs.hasNextPage;
  // Times carry the day once the lines span more than one.
  const withDay = lines.length > 1 && lines[0].at.slice(0, 10) !== lines[lines.length - 1].at.slice(0, 10);

  const toolbar = (
    <div className="flex flex-wrap items-center gap-2 px-2">
      <SegmentedControl
        size="sm"
        value={source}
        onValueChange={(s) => setSource(s as Source)}
        options={[
          { value: "runs", label: "Runs" },
          { value: "process", label: "Process" },
        ]}
      />
      <SegmentedControl
        size="sm"
        value={level}
        onValueChange={(l) => setLevel(l as LogLevel | "all")}
        options={[{ value: "all", label: "All" }, ...LOG_LEVELS.map((l) => ({ value: l, label: l[0].toUpperCase() + l.slice(1) }))]}
      />
      <div className="relative min-w-0 flex-1 sm:max-w-xs">
        <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
        <Input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Search lines" className="h-8 pl-8" aria-label="Search log lines" />
      </div>
      {range.picked && source === "runs" ? (
        <button type="button" className="af-btn bg-press" data-size="sm" onClick={onClearPick} aria-label="Show the whole window">
          {bucketLabel(range.from, range.bucketSeconds)}
          <X aria-hidden />
        </button>
      ) : null}
      <span className="flex-1" />
      <span className="af-figure text-meta text-muted-foreground">
        {lines.length.toLocaleString()}
        {more ? "+" : ""} lines
      </span>
      <button
        type="button"
        className={cn("af-btn", live && "bg-press")}
        data-size="sm"
        aria-pressed={live}
        aria-disabled={source === "runs" && !canLive ? true : undefined}
        title={source === "runs" && !canLive ? "Live needs a window ending now" : `Refresh every ${LIVE_MS / 1000}s`}
        onClick={() => {
          if (source === "runs" && !canLive) return;
          setLive((x) => !x);
        }}
      >
        <Radio aria-hidden className={cn(live && "text-status-success")} />
        Live
      </button>
    </div>
  );

  let body;
  if (error) {
    const proxy = error instanceof NodeLogsError;
    body = (
      <Empty
        title={proxy ? "No process logs" : "Couldn't load logs"}
        detail={proxy ? "Node doesn't serve them. Try Runs." : "Try again shortly"}
        hint={proxy ? `Log proxy: HTTP ${error.status}${error.code ? ` (${error.code})` : ""}` : error.message}
      />
    );
  } else if (loading) {
    body = <Empty title="Loading…" />;
  } else if (lines.length === 0) {
    body = <Empty title={search || level !== "all" ? "No matching lines" : "No lines in window"} />;
  } else {
    body = (
      <div ref={scroller} className="relative h-[26rem] overflow-auto overscroll-contain font-mono text-meta" role="log" aria-label={`${source === "runs" ? "Run" : "Process"} logs`}>
        <div style={{ height: v.getTotalSize(), position: "relative" }}>
          {items.map((it) => {
            const l = lines[it.index];
            return (
              <div
                key={l.key}
                className="group absolute inset-x-0 grid grid-cols-[var(--log-time)_3rem_minmax(0,9rem)_minmax(0,1fr)_1.5rem] items-center gap-x-3 px-2 hover:bg-well"
                style={{ top: it.start, height: ROW, ["--log-time" as string]: withDay ? "8.5rem" : "4.5rem" }}
              >
                <span className="text-muted-foreground" title={new Date(l.at).toUTCString()}>
                  {hms(l.at, withDay)}
                </span>
                <span className={cn("uppercase", LEVEL_INK[l.level])}>{l.level}</span>
                <span className="truncate text-muted-foreground" translate="no">
                  {l.tag}
                </span>
                <span className={cn("truncate", l.level === "error" ? "text-status-error" : "text-foreground")} title={l.message}>
                  {l.message}
                </span>
                {l.run ? (
                  <Link to={`/runs/${encodeURIComponent(l.run)}`} className="flex justify-end text-muted-foreground opacity-0 hover:text-foreground focus-visible:opacity-100 group-hover:opacity-100" aria-label={`Open run ${l.run}`} title={l.run}>
                    <ArrowUpRight className="size-3.5" aria-hidden />
                  </Link>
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
    <Section
      title="Logs"
      id="logs"
      actions={
        <>
          <Hint label="About logs">Runs: lines from runs, UTC. Process: the node&apos;s stdout.</Hint>
          <Link to={logsHref({ node: [nodeId], range: "custom", from: range.from, to: range.to })} className="af-btn" data-size="sm" data-variant="quiet">
            Open in Logs
            <ArrowUpRight aria-hidden />
          </Link>
        </>
      }
    >
      {toolbar}
      <div className="rounded-panel bg-well py-1">{body}</div>
    </Section>
  );
}

function Empty({ title, detail, hint }: { title: string; detail?: string; hint?: string }) {
  return (
    <div className="flex h-24 flex-col items-center justify-center gap-0.5 text-meta" role="status" title={hint}>
      <span className="text-body text-foreground">{title}</span>
      {detail ? <span className="text-muted-foreground">{detail}</span> : null}
    </div>
  );
}
