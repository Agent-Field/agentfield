import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { keepPreviousData, useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { Radio, WrapText, Rows3 } from "lucide-react";
import { PageHeader, EmptyState, ErrorState, SkelRows } from "@/components/kit/Kit";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { TooltipProvider } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { fetchLogHistogram, fetchLogPage, fetchLogPatterns, fetchLogTail, type LogLine } from "@/services/logsApi";
import { RunTimeline } from "@/pages/runLog/RunTimeline";
import { createTimeBus } from "@/pages/runLog/timeBus";
import type { Domain } from "@/pages/runLog/timeNavigator";
import {
  clearFilters,
  filterFor,
  isFiltered,
  parseLogsQuery,
  toLogsParams,
  windowEndingAt,
  windowFor,
  type LogRange,
  type LogsQuery,
} from "./logsQuery";
import { LogFacetMenus, LogQueryBar, type LogFacets } from "./LogFilters";
import { LogList, type LogListHandle } from "./LogList";
import { LogPatterns } from "./LogPatterns";
import { LOG_SERIES } from "./LogLevel";

const PAGE = 200;
const TAIL_MS = 2_000;
const BARS = 96;
const DAY = 86_400_000;
const nf = new Intl.NumberFormat();
const compact = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });

const RANGE_OPTIONS = [
  { value: "15m", label: "15m" },
  { value: "1h", label: "1h" },
  { value: "24h", label: "24h" },
  { value: "7d", label: "7d" },
  { value: "30d", label: "30d" },
  { value: "custom", label: "Custom" },
] as const;

function useNow(ms: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), ms);
    return () => window.clearInterval(t);
  }, [ms]);
  return now;
}

function formatWhen(ms: number): string {
  return new Date(ms).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

/**
 * Every line every agent node emitted, across the fleet. Volume by level on top (drag to zoom), the lines below,
 * newest first, or the same lines grouped into patterns. Every filter, the window, the view and the open line live
 * in the URL.
 */
export default function LogsPage() {
  const [params, setParams] = useSearchParams();
  const query = useMemo(() => parseLogsQuery(params), [params]);
  const setQuery = useCallback(
    (q: LogsQuery, opts?: { push?: boolean }) => setParams(toLogsParams(q), { replace: !opts?.push }),
    [setParams],
  );
  const now = useNow(60_000);
  // While live, the window holds where it was when the tail started; new lines arrive through the tail.
  const liveFrom = useRef<number | null>(null);
  if (query.live && liveFrom.current == null) liveFrom.current = now;
  if (!query.live) liveFrom.current = null;
  const windowNow = liveFrom.current ?? now;
  const win = useMemo(() => windowFor(query, windowNow), [query, windowNow]);
  const filter = useMemo(() => filterFor(query, win), [query, win]);
  // The query key ignores the open line and the display toggles: they change nothing on the server.
  const key = useMemo(() => {
    const p = toLogsParams({ ...query, line: undefined, wrap: false, density: "comfortable", live: false, view: "lines" });
    p.set("from", win.from.toISOString());
    p.set("to", win.to.toISOString());
    return p.toString();
  }, [query, win]);

  const hist = useQuery({
    queryKey: ["logs-histogram", key],
    queryFn: ({ signal }) => fetchLogHistogram(filter, BARS, signal),
    placeholderData: keepPreviousData,
    refetchInterval: query.live ? 10_000 : false,
    retry: false,
    staleTime: 15_000,
  });
  const latest = hist.data?.latest_at ? Date.parse(hist.data.latest_at) : null;

  // The default window shows data: with no range chosen and the fleet quiet for over an hour, open on the day that
  // ends at the newest line, so its lines fill the chart instead of a sliver at its edge.
  useEffect(() => {
    if (query.range || !hist.data || latest == null || latest >= now - 3_600_000) return;
    setQuery({ ...query, range: "custom", ...windowEndingAt(latest) });
  }, [query, hist.data, latest, now, setQuery]);

  const pages = useInfiniteQuery({
    queryKey: ["logs-lines", key],
    queryFn: ({ pageParam, signal }) => fetchLogPage(filter, pageParam, PAGE, signal),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (last) => last.next_cursor,
    enabled: query.view === "lines",
    retry: false,
    staleTime: 30_000,
  });
  const patterns = useQuery({
    queryKey: ["logs-patterns", key],
    queryFn: ({ signal }) => fetchLogPatterns(filter, 24, signal),
    enabled: query.view === "patterns",
    placeholderData: keepPreviousData,
    retry: false,
    staleTime: 30_000,
  });

  /* ── Live tail ─────────────────────────────────────────────────────── */
  const [tail, setTail] = useState<LogLine[]>([]);
  const [pending, setPending] = useState<LogLine[]>([]);
  const [fresh, setFresh] = useState<Set<number>>(new Set());
  const atTop = useRef(true);
  const cursor = useRef<number | null>(null);
  const firstPage = pages.data?.pages[0];
  useEffect(() => {
    setTail([]);
    setPending([]);
    cursor.current = null;
  }, [key]);
  useEffect(() => {
    if (cursor.current == null && firstPage?.last_event != null) cursor.current = firstPage.last_event;
  }, [firstPage]);
  useEffect(() => {
    if (!query.live || query.view !== "lines") return;
    let stop = false;
    let timer: number | undefined;
    const ctl = new AbortController();
    const poll = async () => {
      if (cursor.current != null) {
        try {
          const page = await fetchLogTail(filter, cursor.current, ctl.signal);
          if (stop) return;
          if (page.last_event != null) cursor.current = page.last_event;
          if (page.lines.length) {
            const newest = [...page.lines].reverse();
            if (atTop.current) {
              setTail((t) => [...newest, ...t].slice(0, 5_000));
              setFresh(new Set(newest.map((l) => l.event_id)));
            } else setPending((p) => [...newest, ...p].slice(0, 5_000));
          }
        } catch {
          // A missed poll is retried on the next tick.
        }
      }
      if (!stop) timer = window.setTimeout(poll, TAIL_MS);
    };
    timer = window.setTimeout(poll, TAIL_MS);
    return () => {
      stop = true;
      ctl.abort();
      window.clearTimeout(timer);
    };
  }, [query.live, query.view, filter]);
  useEffect(() => {
    if (!fresh.size) return;
    const t = window.setTimeout(() => setFresh(new Set()), 1_600);
    return () => window.clearTimeout(t);
  }, [fresh]);

  const listRef = useRef<LogListHandle>(null);
  const jump = () => {
    setTail((t) => [...pending, ...t].slice(0, 5_000));
    setFresh(new Set(pending.map((l) => l.event_id)));
    setPending([]);
    atTop.current = true;
    listRef.current?.scrollToTop();
  };
  const onAtTop = useCallback(
    (top: boolean) => {
      atTop.current = top;
      if (top && pending.length) {
        setTail((t) => [...pending, ...t].slice(0, 5_000));
        setPending([]);
      }
    },
    [pending],
  );

  const lines = useMemo(() => {
    const out = [...tail, ...(pages.data?.pages ?? []).flatMap((p) => p.lines)];
    const seen = new Set<number>();
    return out.filter((l) => (seen.has(l.event_id) ? false : (seen.add(l.event_id), true)));
  }, [tail, pages.data]);
  const lastPage = pages.data?.pages[pages.data.pages.length - 1];
  const onNearEnd = useCallback(() => {
    if (pages.hasNextPage && !pages.isFetchingNextPage && !lastPage?.capped) void pages.fetchNextPage();
  }, [pages, lastPage]);

  /* ── Keys: / finds, L toggles live, P switches view ─────────────── */
  const queryInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "/") {
        e.preventDefault();
        queryInput.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  /* ── Time ─────────────────────────────────────────────────────────── */
  const bus = useMemo(() => createTimeBus(), []);
  const domain: Domain = useMemo(() => ({ from: win.from.getTime(), to: win.to.getTime() }), [win]);
  const commitDomain = useCallback(
    (d: Domain) =>
      setQuery({ ...query, range: "custom", from: new Date(d.from).toISOString(), to: new Date(d.to).toISOString(), live: false, line: undefined }, { push: true }),
    [query, setQuery],
  );
  const jumpToLast = () => {
    if (latest == null) return;
    setQuery({ ...query, range: "custom", ...windowEndingAt(latest), live: false, line: undefined }, { push: true });
  };
  const withDate = win.to.getTime() - win.from.getTime() > DAY || win.from.toDateString() !== new Date(win.to.getTime() - 1).toDateString();

  const facets: LogFacets = (hist.data?.facets ?? {}) as LogFacets;
  const total = hist.data?.total;
  const staleLatest = latest != null && now - latest > 15 * 60_000;

  /* ── Body ─────────────────────────────────────────────────────────── */
  let body;
  if (query.view === "patterns") {
    body = (
      <LogPatterns
        data={patterns.data}
        loading={patterns.isLoading || patterns.isFetching}
        error={patterns.isError ? (patterns.error as Error).message : undefined}
        now={now}
        onRetry={() => void patterns.refetch()}
        onPick={(p) => setQuery({ ...query, pattern: p.pattern, view: "lines", line: undefined }, { push: true })}
      />
    );
  } else if (pages.isError && !lines.length) {
    body = <ErrorState title="Lines didn't load" reason={(pages.error as Error).message} onRetry={() => void pages.refetch()} />;
  } else if (pages.isLoading) {
    body = <SkelRows count={12} label="Reading lines" />;
  } else if (!lines.length) {
    const capped = lastPage?.capped;
    body = capped ? (
      <EmptyState
        title="No match in newest 100k lines"
        action={
          <button type="button" className="af-btn" data-size="sm" onClick={() => void pages.fetchNextPage()}>
            Search older
          </button>
        }
      />
    ) : isFiltered(query) ? (
      <EmptyState
        title="No lines match."
        action={
          <button type="button" className="af-btn" data-size="sm" onClick={() => setQuery(clearFilters(query), { push: true })}>
            Clear filters
          </button>
        }
      />
    ) : (
      <EmptyState
        title="No lines in this range"
        action={
          latest != null ? (
            <button type="button" className="af-btn" data-size="sm" onClick={jumpToLast}>
              Jump to last logs
            </button>
          ) : undefined
        }
      >
        {latest != null ? `Last line ${formatWhen(latest)}.` : "No node has logged yet."}
      </EmptyState>
    );
  } else {
    const footer = pages.isFetchingNextPage ? (
      <span className="text-meta text-muted-foreground">Reading older lines…</span>
    ) : lastPage?.capped ? (
      <span className="flex items-center gap-2 text-meta text-muted-foreground">
        Searched newest 100k lines
        <button type="button" className="af-btn" data-size="sm" onClick={() => void pages.fetchNextPage()}>
          Search older
        </button>
      </span>
    ) : !pages.hasNextPage ? (
      <span className="text-meta text-muted-foreground">Start of range</span>
    ) : null;
    body = (
      <div className="relative flex min-h-0 flex-1 flex-col">
        {pending.length ? (
          <button
            type="button"
            onClick={jump}
            className="af-btn absolute left-1/2 top-2 z-10 -translate-x-1/2 shadow-float"
            data-size="sm"
          >
            {nf.format(pending.length)} new · Jump
          </button>
        ) : null}
        <LogList
          ref={listRef}
          lines={lines}
          query={query}
          withDate={withDate}
          now={now}
          freshIds={fresh}
          onChange={(q) => setQuery(q)}
          onNearEnd={onNearEnd}
          onAtTop={onAtTop}
          footer={footer}
        />
      </div>
    );
  }

  const loaded = lines.length;
  return (
    <TooltipProvider delayDuration={400} skipDelayDuration={300}>
      <div className="-mb-4 flex min-h-0 flex-1 flex-col gap-3 sm:-mb-6">
        <PageHeader
          title="Logs"
          meta={[
            total != null ? `${hist.data && !hist.data.exact ? "≈" : ""}${compact.format(total)} lines` : null,
            latest != null ? (staleLatest ? `Last line ${formatWhen(latest)}` : "Logging now") : null,
          ]}
          actions={
            <button
              type="button"
              className={cn("af-btn", query.live && "bg-press")}
              data-size="sm"
              aria-pressed={query.live}
              title="Show new lines as they arrive"
              onClick={() =>
                setQuery(
                  query.live
                    ? { ...query, live: false }
                    : { ...query, live: true, range: query.range === "custom" || !query.range ? "1h" : query.range, from: undefined, to: undefined, view: "lines" },
                  { push: true },
                )
              }
            >
              <Radio aria-hidden className={cn(query.live && "text-status-success")} />
              {query.live ? "Live" : "Live tail"}
            </button>
          }
        />
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <div className="min-w-0 flex-1">
              <LogQueryBar ref={queryInput} query={query} facets={facets} onChange={(q) => setQuery(q, { push: true })} />
            </div>
            <SegmentedControl
              size="sm"
              value={query.range ?? (query.from ? "custom" : "24h")}
              onValueChange={(v) =>
                v === "custom"
                  ? setQuery({ ...query, range: "custom", from: win.from.toISOString(), to: win.to.toISOString(), live: false }, { push: true })
                  : setQuery({ ...query, range: v as LogRange, from: undefined, to: undefined }, { push: true })
              }
              options={RANGE_OPTIONS}
            />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <LogFacetMenus query={query} facets={facets} loading={hist.isLoading} onChange={(q) => setQuery(q, { push: true })} />
            <span className="flex-1" />
            {staleLatest && latest != null && latest < win.from.getTime() ? (
              <button type="button" className="af-btn" data-size="sm" onClick={jumpToLast}>
                Jump to last logs
              </button>
            ) : null}
          </div>
        </div>
        <RunTimeline
          series={LOG_SERIES}
          domain={domain}
          data={hist.data}
          loading={hist.isLoading}
          error={hist.isError ? (hist.error as Error).message : undefined}
          bus={bus}
          onCommit={commitDomain}
          upHeight={52}
          downHeight={20}
        />
        <div className="flex min-h-[20rem] min-w-0 flex-1 flex-col">
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <Tabs value={query.view} onValueChange={(v) => setQuery({ ...query, view: v as LogsQuery["view"], line: undefined }, { push: true })}>
              <TabsList variant="segmented" density="cosy" className="h-8 p-0.5" aria-label="Show the lines as">
                <TabsTrigger value="lines" variant="segmented" size="sm" className="px-3">
                  Lines
                </TabsTrigger>
                <TabsTrigger value="patterns" variant="segmented" size="sm" className="px-3">
                  Patterns
                </TabsTrigger>
              </TabsList>
            </Tabs>
            <span className="af-figure text-meta text-muted-foreground" role="status">
              {query.view === "lines" && loaded ? `${nf.format(loaded)}${pages.hasNextPage ? "+" : ""} loaded` : ""}
              {query.live ? (tail.length ? ` · ${nf.format(tail.length)} live` : " · Waiting for lines") : ""}
            </span>
            <span className="flex-1" />
            {query.view === "lines" ? (
              <>
                <button
                  type="button"
                  className={cn("af-btn", query.wrap && "bg-press")}
                  data-size="sm"
                  aria-pressed={query.wrap}
                  onClick={() => setQuery({ ...query, wrap: !query.wrap })}
                >
                  <WrapText aria-hidden />
                  Wrap
                </button>
                <button
                  type="button"
                  className={cn("af-btn", query.density === "compact" && "bg-press")}
                  data-size="sm"
                  aria-pressed={query.density === "compact"}
                  onClick={() => setQuery({ ...query, density: query.density === "compact" ? "comfortable" : "compact" })}
                >
                  <Rows3 aria-hidden />
                  Compact
                </button>
              </>
            ) : null}
          </div>
          {body}
        </div>
      </div>
    </TooltipProvider>
  );
}
