import * as React from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { keepPreviousData, useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, Pause, Play, Radio, ZoomIn, ZoomOut } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { Skeleton } from "@/components/ui/skeleton";
import { TooltipProvider, Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useErrorNotification, useSuccessNotification } from "@/components/ui/notification";
import { CANCEL_RUN_COPY } from "@/components/runs/RunLifecycleMenu";
import { useCancelWorkflowTree, usePauseExecution, useResumeExecution } from "@/hooks/queries";
import { getWorkflowDAGLightweight } from "@/services/workflowsApi";
import { getExecutionDetails } from "@/services/executionsApi";
import {
  fetchRunLogFailures,
  fetchRunLogHistogram,
  fetchRunLogPage,
  fetchRunLogReasoners,
  fetchRunLogTail,
  RunLogError,
  type RunLogRow,
} from "@/services/runLogApi";
import { FailingList, FailingSummary } from "./FailingBlock";
import { ReasonersFold, ReasonerTable } from "./ReasonerTable";
import { SecondaryStrip, usePanel } from "./SecondaryStrip";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import { isTerminalStatus, normalizeExecutionStatus } from "@/utils/status";
import { QueryBar, type FacetCounts, type PinnedQuery } from "./QueryBar";
import { FacetButtons } from "./RunFacets";
import { RunTimeline } from "./RunTimeline";
import { RunOverview } from "./RunOverview";
import { createTimeBus, usePreview, type TimeBus } from "./timeBus";
import {
  barsForWidth,
  liveEdge,
  overviewFor,
  previousPeriod,
  queryForDomain,
  zoomAt,
  type Domain,
} from "./timeNavigator";
import { COLUMNS, RunLogList, type RunLogListHandle } from "./RunLogList";
import { RunPeek } from "./RunPeek";
import {
  chipsFor,
  clearFilters,
  DEFAULT_QUERY,
  formatTimeRange,
  excludesFailures,
  isFiltered,
  parseQuery,
  RANGE_LABELS,
  shiftWindow,
  toSearchParams,
  windowFor,
  type RangeKey,
  type RunLogQuery,
} from "./runLogQuery";

const PAGE_SIZE = 100;
const TAIL_POLL_MS = 3_000;
const SLOW_MS = 2_000;
const DIM_AFTER_MS = 300;
const PINS_KEY = "agentfield.runs.pins";
const SCROLL_KEY = "agentfield.runs.scroll:";
const DAY_MS = 86_400_000;

function readScroll(search: string): number | undefined {
  try {
    const v = sessionStorage.getItem(SCROLL_KEY + search);
    return v ? Number(v) : undefined;
  } catch {
    return undefined;
  }
}

function writeScroll(search: string, offset: number) {
  try {
    sessionStorage.setItem(SCROLL_KEY + search, String(Math.round(offset)));
  } catch {
    // Back still restores the query and the open run; only the scroll is lost.
  }
}

const nf = new Intl.NumberFormat();

const RANGE_OPTIONS = [
  { value: "15m", label: "15m" },
  { value: "1h", label: "1h" },
  { value: "24h", label: "24h" },
  { value: "7d", label: "7d" },
  { value: "30d", label: "30d" },
  { value: "custom", label: "Custom" },
] as const;

/** A Date as the value of <input type="datetime-local"> in local time. */
function toLocalInput(d: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`;
}

const WIDER: Partial<Record<RangeKey, RangeKey>> = { "15m": "1h", "1h": "24h", "24h": "7d", "7d": "30d", custom: "24h" };

function readPins(): PinnedQuery[] {
  try {
    const raw = localStorage.getItem(PINS_KEY);
    return raw ? (JSON.parse(raw) as PinnedQuery[]) : [];
  } catch {
    return [];
  }
}

function writePins(pins: PinnedQuery[]) {
  try {
    localStorage.setItem(PINS_KEY, JSON.stringify(pins));
  } catch {
    // Pins are a convenience; without storage they last for the visit.
  }
}

function useDelayedFlag(on: boolean, ms: number): boolean {
  const [flag, setFlag] = useState(false);
  useEffect(() => {
    if (!on) {
      setFlag(false);
      return;
    }
    const t = window.setTimeout(() => setFlag(true), ms);
    return () => window.clearTimeout(t);
  }, [on, ms]);
  return flag;
}

function useElapsed(on: boolean): number {
  const [s, setS] = useState(0);
  useEffect(() => {
    if (!on) {
      setS(0);
      return;
    }
    const t0 = Date.now();
    const t = window.setInterval(() => setS(Math.floor((Date.now() - t0) / 1000)), 500);
    return () => window.clearInterval(t);
  }, [on]);
  return s;
}

/** The window being dragged, in words, beside the count; re-renders only itself. */
function PreviewSpan({ bus }: { bus: TimeBus }) {
  const p = usePreview(bus);
  if (!p) return null;
  return <span className="text-foreground"> · {formatTimeRange(new Date(p.from), new Date(p.to))}</span>;
}

/** Plot width, rounded so a resize asks for new bars only every 100 px. */
function useRoundedWidth(ref: React.RefObject<HTMLElement | null>): number {
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(100, Math.round(e.contentRect.width / 100) * 100)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return w;
}

function delta(now: number, before: number): string {
  const pct = Math.round(((now - before) / before) * 100);
  return pct === 0 ? "same" : `${pct > 0 ? "+" : "−"}${Math.abs(pct)}%`;
}

function isTyping(el: EventTarget | null): boolean {
  const t = el as HTMLElement | null;
  return !!t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable);
}

export function RunsLogPage() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const showSuccess = useSuccessNotification();
  const showError = useErrorNotification();
  const [panel, togglePanel] = usePanel();

  const query = useMemo(() => parseQuery(params), [params]);
  const setQuery = useCallback(
    (next: RunLogQuery, opts?: { push?: boolean }) => {
      const p = toSearchParams(next);
      if (params.get("v")) p.set("v", params.get("v")!);
      // A new time window is a step Back can undo; filters and the open run replace in place.
      setParams(p, { replace: !opts?.push });
    },
    [params, setParams],
  );

  // The list holds one window per query; new runs arrive through the tail.
  const listKey = useMemo(() => JSON.stringify({ ...query, run: undefined }), [query]);
  // Bumped to load runs the tail counted but didn't fetch (the "N new runs" pill after a gap).
  const [reloads, setReloads] = useState(0);
  const anchor = useMemo(() => new Date(), [listKey, reloads]); // eslint-disable-line react-hooks/exhaustive-deps
  const window_ = useMemo(() => windowFor(query, anchor), [query, anchor]);

  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 15_000);
    return () => window.clearInterval(t);
  }, []);

  /* ── List ─────────────────────────────────────────────────────── */
  const list = useInfiniteQuery({
    queryKey: ["run-log", listKey, anchor.toISOString()],
    queryFn: ({ pageParam, signal }) => fetchRunLogPage(query, window_, pageParam, PAGE_SIZE, signal),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (last) => last.next_cursor || undefined,
    placeholderData: keepPreviousData,
    staleTime: 30_000,
    retry: (n, err) => !(err instanceof RunLogError && err.status >= 400 && err.status < 500) && n < 1,
  });

  /* ── Histogram and facet counts ────────────────────────────────── */
  const [tailOn, setTailOn] = useState(query.range === "15m");
  const histKey = useMemo(() => JSON.stringify({ ...query, run: undefined, sort: undefined }), [query]);
  const histMinute = tailOn && query.range !== "custom" ? Math.floor(now / 60_000) : 0;
  const histWindow = useMemo(
    () => (histMinute ? windowFor(query, new Date(now)) : window_),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [histMinute, window_],
  );
  const chartRef = useRef<HTMLDivElement>(null);
  const chartWidth = useRoundedWidth(chartRef);
  // Bars adapt to the zoom: about one per 8 px, so 24 h reads in 10-minute bars and 1 h in minutes.
  const bars = barsForWidth(chartWidth || 1200);
  const hist = useQuery({
    queryKey: ["run-log-histogram", histKey, histWindow.from.toISOString(), histWindow.to.toISOString(), bars],
    queryFn: ({ signal }) => fetchRunLogHistogram(query, histWindow, bars, signal),
    placeholderData: keepPreviousData,
    staleTime: 30_000,
    retry: 1,
  });

  /* ── Time navigator ────────────────────────────────────────────── */
  const bus = useMemo(() => createTimeBus(), []);
  const domain: Domain = useMemo(() => ({ from: histWindow.from.getTime(), to: histWindow.to.getTime() }), [histWindow]);
  const edge = liveEdge(now);
  const overviewRef = useRef<Domain | undefined>(undefined);
  const overview = useMemo(() => {
    const o = overviewFor(domain, liveEdge(Date.now()), overviewRef.current);
    overviewRef.current = o;
    return o;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [domain, edge]);
  const overviewHist = useQuery({
    queryKey: ["run-log-histogram", histKey, new Date(overview.from).toISOString(), new Date(overview.to).toISOString(), "overview", chartWidth],
    queryFn: ({ signal }) =>
      fetchRunLogHistogram(query, { from: new Date(overview.from), to: new Date(overview.to) }, barsForWidth(chartWidth || 1200, 4), signal),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
    retry: 1,
  });
  const prevDomain = useMemo(() => previousPeriod(domain), [domain]);
  const prevHist = useQuery({
    queryKey: ["run-log-histogram", histKey, new Date(prevDomain.from).toISOString(), new Date(prevDomain.to).toISOString(), bars],
    queryFn: ({ signal }) =>
      fetchRunLogHistogram(query, { from: new Date(prevDomain.from), to: new Date(prevDomain.to) }, bars, signal),
    enabled: !!query.compare,
    staleTime: 60_000,
    retry: 1,
  });
  const commitDomain = useCallback(
    (d: Domain) => {
      const next = { ...queryForDomain(query, d, liveEdge(Date.now())), run: undefined };
      // The same window again (a drag that hit the live edge, say): drop the preview, nothing to load.
      if (toSearchParams(next).toString() === toSearchParams({ ...query, run: undefined }).toString()) bus.setPreview(null);
      else setQuery(next, { push: true });
    },
    [query, setQuery, bus],
  );
  const onHoverRow = useCallback((row: RunLogRow | null) => bus.setMarker(row ? Date.parse(row.started_at) : null), [bus]);

  const facets: FacetCounts = useMemo(() => {
    const f = hist.data?.facets ?? {};
    return { status: f.status, agent: f.agent, reasoner: f.reasoner };
  }, [hist.data]);

  /* ── Failing and reasoners ─────────────────────────────────────── */
  const failKey = useMemo(() => JSON.stringify({ ...query, run: undefined, sort: undefined, cause: undefined, status: undefined, list: undefined }), [query]);
  const failures = useQuery({
    queryKey: ["run-log-failures", failKey, window_.from.toISOString(), window_.to.toISOString()],
    queryFn: ({ signal }) => fetchRunLogFailures(query, window_, 24, signal),
    placeholderData: keepPreviousData,
    staleTime: 30_000,
    retry: 1,
  });
  const reasonerSummary = useQuery({
    queryKey: ["run-log-reasoners", query.agent.join(","), window_.from.toISOString(), window_.to.toISOString()],
    queryFn: ({ signal }) => fetchRunLogReasoners(query, window_, 24, signal),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
    retry: 1,
  });
  const reasonerStats = useMemo(() => new Map((reasonerSummary.data?.reasoners ?? []).map((r) => [r.reasoner, r])), [reasonerSummary.data]);
  const p95 = useMemo(() => {
    const m = new Map<string, number>();
    for (const r of reasonerSummary.data?.reasoners ?? []) if (r.p95_ms != null && r.duration_sample >= 20) m.set(`${r.agent}/${r.reasoner}`, r.p95_ms);
    return m;
  }, [reasonerSummary.data]);
  const causes = failures.data?.groups ?? [];
  const causeLabel = query.cause ? causes.find((g) => g.id === query.cause)?.cause ?? (failures.data?.last_failure?.cause_id === query.cause ? failures.data.last_failure.cause : undefined) : undefined;

  /* ── Live tail ─────────────────────────────────────────────────── */
  const [liveRows, setLiveRows] = useState<RunLogRow[]>([]);
  const [pending, setPending] = useState<RunLogRow[]>([]);
  const [pendingCount, setPendingCount] = useState<{ n: number; capped: boolean }>({ n: 0, capped: false });
  const [freshIds, setFreshIds] = useState<Set<string>>(new Set());
  const [atTop, setAtTop] = useState(true);
  const [hovering, setHovering] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const topCursor = useRef<string | undefined>(undefined);
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    setLiveRows([]);
    setPending([]);
    setPendingCount({ n: 0, capped: false });
    topCursor.current = undefined;
  }, [listKey, anchor]);

  useEffect(() => {
    const first = list.data?.pages[0];
    if (first && !list.isPlaceholderData && !topCursor.current) topCursor.current = first.top_cursor;
  }, [list.data, list.isPlaceholderData]);

  // A brushed or custom window is history; the tail follows "now" only.
  useEffect(() => {
    setTailOn(query.range === "15m");
  }, [query.range]);

  const paused = hovering || selected.size > 0 || !!query.run;
  const canTail = tailOn && query.range !== "custom" && query.sort === "newest";

  const insert = useCallback((rows: RunLogRow[]) => {
    if (!rows.length) return;
    setLiveRows((cur) => [...rows, ...cur]);
    // Keep the keyboard on the same run: rows above it moved it down.
    setActiveIndex((i) => i + rows.length);
    setFreshIds(new Set(rows.map((r) => r.root_execution_id)));
    window.setTimeout(() => setFreshIds(new Set()), 400);
  }, []);

  useEffect(() => {
    if (!canTail) return;
    let stop = false;
    const ctrl = new AbortController();
    const tick = async () => {
      if (stop || document.hidden || !topCursor.current) return;
      try {
        const tail = await fetchRunLogTail(query, window_, topCursor.current, ctrl.signal);
        if (stop) return;
        topCursor.current = tail.top_cursor;
        if (tail.gap) {
          // More arrived than one tail holds: count them, then reload on demand.
          setPendingCount((c) => ({ n: c.n + tail.count, capped: tail.capped }));
          return;
        }
        if (!tail.runs.length) return;
        setPending((cur) => [...tail.runs, ...cur]);
      } catch {
        // A missed tick is retried on the next one.
      }
    };
    const t = window.setInterval(tick, TAIL_POLL_MS);
    return () => {
      stop = true;
      ctrl.abort();
      window.clearInterval(t);
    };
  }, [canTail, query, window_]);

  // New runs go straight in only when the reader is at the top and idle.
  useEffect(() => {
    if (!pending.length || paused || !atTop) return;
    insert(pending);
    setPending([]);
  }, [pending, paused, atTop, insert]);

  const newCount = pending.length + pendingCount.n;

  /* ── Rows and the open run ─────────────────────────────────────── */
  const rows = useMemo(() => {
    const paged = list.data?.pages.flatMap((p) => p.runs) ?? [];
    if (!liveRows.length) return paged;
    const seen = new Set(liveRows.map((r) => r.root_execution_id));
    return [...liveRows, ...paged.filter((r) => !seen.has(r.root_execution_id))];
  }, [list.data, liveRows]);

  const listRef = useRef<RunLogListHandle>(null);
  const queryInputRef = useRef<HTMLInputElement>(null);
  const loadedRow = query.run ? rows.find((r) => r.run_id === query.run) : undefined;
  // A shared link can name a run outside this window: look it up by ID so the panel still opens.
  const linked = useQuery({
    queryKey: ["run-log-one", query.run],
    queryFn: ({ signal }) =>
      fetchRunLogPage({ ...DEFAULT_QUERY, text: query.run! }, { from: new Date(0), to: new Date() }, undefined, 1, signal),
    enabled: !!query.run && !loadedRow && !!list.data && !list.isPlaceholderData,
    staleTime: 60_000,
  });
  const openRow = loadedRow ?? linked.data?.runs.find((r) => r.run_id === query.run);

  const openRun = useCallback((row: RunLogRow) => setQuery({ ...query, run: row.run_id }), [query, setQuery]);
  const listSearch = useMemo(() => toSearchParams({ ...query, run: undefined }).toString(), [query]);
  const initialOffset = useMemo(() => readScroll(listSearch), [listSearch]);
  // The full run page. The list's query, open run and scroll stay in history, so Back returns to them.
  const runHref = useCallback((row: RunLogRow) => `/runs/${encodeURIComponent(row.run_id)}`, []);
  const openFull = useCallback(
    (row: RunLogRow) => {
      writeScroll(listSearch, listRef.current?.scrollOffset() ?? 0);
      if (query.run !== row.run_id) setQuery({ ...query, run: row.run_id });
      navigate(runHref(row));
    },
    [listSearch, query, setQuery, navigate, runHref],
  );
  const rememberScroll = useCallback(() => writeScroll(listSearch, listRef.current?.scrollOffset() ?? 0), [listSearch]);

  // An exact run or execution id typed in the bar opens that run. Only once per typed id, so Back lands on the list.
  const jumped = useRef<string | undefined>(undefined);
  const match = list.data?.pages[0]?.match;
  useEffect(() => {
    if (!match || !query.text || list.isPlaceholderData || jumped.current === query.text) return;
    jumped.current = query.text;
    writeScroll(listSearch, 0);
    navigate(`/runs/${encodeURIComponent(match)}`);
  }, [match, query.text, list.isPlaceholderData, listSearch, navigate]);
  const closeRun = useCallback(() => setQuery({ ...query, run: undefined }), [query, setQuery]);

  const prefetchTimer = useRef<number | undefined>(undefined);
  const prefetch = useCallback(
    (row: RunLogRow) => {
      window.clearTimeout(prefetchTimer.current);
      prefetchTimer.current = window.setTimeout(() => {
        void queryClient.prefetchQuery({ queryKey: ["run-dag", row.run_id], queryFn: () => getWorkflowDAGLightweight(row.run_id), staleTime: 30_000 });
        void queryClient.prefetchQuery({ queryKey: ["step-detail", row.root_execution_id], queryFn: () => getExecutionDetails(row.root_execution_id), staleTime: 30_000 });
      }, 120);
    },
    [queryClient],
  );

  const copyLink = useCallback(
    (runId: string) => {
      const p = toSearchParams({ ...query, run: runId });
      const url = `${window.location.origin}${window.location.pathname}?${p}`;
      void navigator.clipboard.writeText(url).then(
        () => showSuccess("Link copied"),
        () => showError("Couldn't copy the link"),
      );
    },
    [query, showSuccess, showError],
  );

  /* ── States ────────────────────────────────────────────────────── */
  const fetchingFresh = (list.isFetching && !list.isFetchingNextPage) || hist.isFetching;
  const dim = useDelayedFlag(list.isPlaceholderData && list.isFetching, DIM_AFTER_MS);
  const slow = useDelayedFlag(fetchingFresh, SLOW_MS);
  const elapsed = useElapsed(fetchingFresh);
  const [stopped, setStopped] = useState(false);
  useEffect(() => setStopped(false), [listKey]);
  const cancelQuery = () => {
    void queryClient.cancelQueries({ queryKey: ["run-log", listKey] });
    void queryClient.cancelQueries({ queryKey: ["run-log-histogram", histKey] });
    setStopped(true);
  };

  // A new query that fails keeps the last answer on screen, dimmed, under the error.
  const lastGood = useRef<RunLogRow[]>([]);
  if (list.data && !list.isPlaceholderData && rows.length) lastGood.current = rows;
  const keptRows = list.isError && !rows.length ? lastGood.current : rows;
  const firstLoad = list.isLoading && !list.data;
  const listError = list.error as RunLogError | null;
  const loaded = !!list.data && !list.isPlaceholderData;
  const empty = loaded && rows.length === 0;
  const total = hist.data && !hist.isPlaceholderData ? hist.data.total : null;
  const rangeLabel =
    query.range === "custom"
      ? formatTimeRange(window_.from, window_.to)
      : RANGE_LABELS[query.range];
  const failedTotal = useMemo(
    () => (hist.data?.facets?.status ?? []).filter((v) => ["failed", "timeout"].includes(v.value)).reduce((a, v) => a + v.count, 0),
    [hist.data],
  );

  /* ── Bulk actions ──────────────────────────────────────────────── */
  const pauseMutation = usePauseExecution();
  const resumeMutation = useResumeExecution();
  const cancelTree = useCancelWorkflowTree();
  const [cancelOpen, setCancelOpen] = useState(false);
  const selectedRows = rows.filter((r) => selected.has(r.run_id));
  const st = (r: RunLogRow) => normalizeExecutionStatus(r.status);
  const runningSel = selectedRows.filter((r) => st(r) === "running");
  const pausedSel = selectedRows.filter((r) => st(r) === "paused");
  const cancellable = selectedRows.filter((r) => !isTerminalStatus(r.status));

  const bulk = async (targets: RunLogRow[], fn: (r: RunLogRow) => Promise<unknown>, verb: string) => {
    const res = await Promise.allSettled(targets.map(fn));
    const ok = res.filter((x) => x.status === "fulfilled").length;
    if (ok === targets.length) showSuccess(`${nf.format(ok)} ${ok === 1 ? "run" : "runs"} ${verb}`);
    else showError(`${nf.format(targets.length - ok)} of ${nf.format(targets.length)} runs weren't ${verb}`);
    void queryClient.invalidateQueries({ queryKey: ["run-log"] });
  };

  const toggleSelect = useCallback((row: RunLogRow) => {
    setSelected((cur) => {
      const next = new Set(cur);
      if (next.has(row.run_id)) next.delete(row.run_id);
      else next.add(row.run_id);
      return next;
    });
  }, []);

  /* ── Keyboard ──────────────────────────────────────────────────── */
  const move = (to: number) => {
    const i = Math.min(rows.length - 1, Math.max(0, to));
    setActiveIndex(i);
    listRef.current?.focusRow(i);
  };
  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "Escape") {
      if (query.run) {
        e.preventDefault();
        closeRun();
        listRef.current?.focusRow(activeIndex);
      } else if (selected.size) {
        e.preventDefault();
        setSelected(new Set());
      }
      return;
    }
    if (isTyping(e.target)) return;
    const row = rows[activeIndex];
    switch (e.key) {
      case "/":
        e.preventDefault();
        queryInputRef.current?.focus();
        break;
      case "j":
        e.preventDefault();
        move(activeIndex + 1);
        break;
      case "k":
        e.preventDefault();
        move(activeIndex - 1);
        break;
      case "Enter":
        // Enter opens the full run page; a click opens the preview.
        if (row && (e.target as HTMLElement).getAttribute("role") === "row") {
          e.preventDefault();
          openFull(row);
        }
        break;
      case "o":
        if (row) {
          e.preventDefault();
          openRun(row);
        }
        break;
      case " ":
      case "x":
        // Row checkboxes stay out of the tab order (one stop per grid); Space or x selects the focused row.
        if (row && (e.target as HTMLElement).getAttribute("role") === "row") {
          e.preventDefault();
          toggleSelect(row);
        }
        break;
      case "[":
      case "]":
        e.preventDefault();
        setQuery({ ...shiftWindow(query, e.key === "[" ? -1 : 1, new Date()), run: undefined });
        break;
      case "t":
        e.preventDefault();
        if (query.range !== "custom") setTailOn((on) => !on);
        break;
      case "c":
        if (row) {
          e.preventDefault();
          void navigator.clipboard.writeText(row.run_id).then(() => showSuccess("Run ID copied"));
        }
        break;
    }
  };

  // Shortcuts also work before focus enters the page (focus on <body>).
  const keyRef = useRef(onKeyDown);
  keyRef.current = onKeyDown;
  useEffect(() => {
    const onDocKey = (e: KeyboardEvent) => {
      if (e.target === document.body) keyRef.current(e as unknown as ReactKeyboardEvent);
    };
    document.addEventListener("keydown", onDocKey);
    return () => document.removeEventListener("keydown", onDocKey);
  }, []);

  /* ── Pins ──────────────────────────────────────────────────────── */
  const [pins, setPins] = useState<PinnedQuery[]>(readPins);
  const search = useMemo(() => toSearchParams({ ...query, run: undefined }).toString(), [query]);
  const pinned = pins.some((p) => p.search === search);
  const togglePin = () => {
    const label = [...chipsFor(query, causeLabel).map((c) => c.label), RANGE_LABELS[query.range]].join(" · ");
    const next = pinned ? pins.filter((p) => p.search !== search) : [{ label, search }, ...pins].slice(0, 12);
    setPins(next);
    writePins(next);
  };

  /* ── Panel width ───────────────────────────────────────────────── */
  const [panelPct, setPanelPct] = useState(40);
  const splitRef = useRef<HTMLDivElement>(null);
  const dragPanel = (e: ReactPointerEvent) => {
    const el = splitRef.current;
    if (!el) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const rect = el.getBoundingClientRect();
    const onMove = (ev: PointerEvent) => setPanelPct(Math.min(65, Math.max(28, ((rect.right - ev.clientX) / rect.width) * 100)));
    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  /* ── Render ────────────────────────────────────────────────────── */
  const widen = WIDER[query.range];
  const emptyChip = chipsFor(query, causeLabel).map((c) => c.label).join(" ");
  const header = (
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2 pt-4">
      <div className="flex min-w-0 items-baseline gap-3">
        <h1 className="af-title">Runs</h1>
        <p className="truncate text-meta tabular-nums text-muted-foreground" aria-live="polite">
          {total === null ? (
            <Skeleton className="inline-block h-4 w-40 align-middle" />
          ) : (
            <>
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className={cn(!hist.data?.exact && "cursor-help")}>
                    {hist.data?.exact ? "" : "≈ "}
                    {nf.format(total)} {total === 1 ? "run" : "runs"}
                  </span>
                </TooltipTrigger>
                <TooltipContent className="max-w-xs text-meta">
                  {hist.data?.exact ? rangeLabel : `${rangeLabel}. Edge minutes estimated.`}
                </TooltipContent>
              </Tooltip>
              {failedTotal > 0 && query.status.length === 0 ? (
                <span className={statusTone.error.fg}> · {nf.format(failedTotal)} failed</span>
              ) : null}
              {query.compare && prevHist.data && prevHist.data.total > 0 ? (
                <span> · {delta(total, prevHist.data.total)} vs before</span>
              ) : null}
              <PreviewSpan bus={bus} />
            </>
          )}
        </p>
      </div>
      <div className="flex items-center gap-2">
        {query.range !== "custom" ? (
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="sm"
                className={cn("gap-1.5", tailOn && "bg-press")}
                aria-pressed={tailOn}
                onClick={() => setTailOn((on) => !on)}
              >
                <Radio className={cn("size-4", tailOn && statusTone.info.fg)} aria-hidden />
                {tailOn ? "Live" : "Live off"}
              </Button>
            </TooltipTrigger>
            <TooltipContent className="text-meta">
              {tailOn ? "New runs stream in. T stops." : "Stream new runs. Press T."}
            </TooltipContent>
          </Tooltip>
        ) : null}
      </div>
    </div>
  );

  const stateLine = slow && !stopped ? (
    <div className="flex h-9 items-center gap-3 text-body text-muted-foreground" role="status">
      <span className="tabular-nums">Counting · {elapsed} s</span>
      <Button variant="ghost" size="sm" onClick={cancelQuery}>
        Cancel
      </Button>
    </div>
  ) : stopped && fetchingFresh === false && list.isPlaceholderData ? (
    <p className="flex h-9 items-center text-body text-muted-foreground" role="status">
      Stopped. Showing earlier results.
    </p>
  ) : listError && keptRows.length ? (
    <div className={cn("flex min-h-9 flex-wrap items-center gap-3 rounded-md px-3 py-1.5 text-body", statusTone.error.bg)} role="alert">
      <span className={statusTone.error.fg} title={listError.message}>Couldn't refresh. Showing older results.</span>
      <Button variant="ghost" size="sm" onClick={() => void list.refetch()}>
        Try again
      </Button>
    </div>
  ) : null;

  const listBody = firstLoad ? (
    <div className="flex-1 space-y-px overflow-hidden" aria-hidden>
      {Array.from({ length: 14 }, (_, i) => (
        <div key={i} className={cn("grid h-10 items-center gap-0 border-b border-border/50 pr-3", COLUMNS)}>
          <span />
          <Skeleton className="h-4 w-16" />
          <Skeleton className="h-4" style={{ width: `${40 + ((i * 23) % 45)}%` }} />
          <Skeleton className="h-4 w-20" />
          <Skeleton className="h-4 w-14" />
          <Skeleton className="ml-auto h-4 w-16" />
        </div>
      ))}
    </div>
  ) : listError && !keptRows.length ? (
    <div className="flex flex-1 flex-col items-start gap-3 px-3 py-10" role="alert">
      <p className="text-body font-medium">Couldn't load runs</p>
      <p className="text-meta text-muted-foreground">{listError.message}</p>
      <Button size="sm" onClick={() => void list.refetch()}>
        Try again
      </Button>
    </div>
  ) : empty ? (
    <div className="flex flex-1 flex-col items-start gap-3 px-3 py-8">
      {isFiltered(query) ? (
        <>
          <p className="text-body font-medium">
            No matches {emptyChip ? <span className="font-mono text-meta">{emptyChip}</span> : null}
          </p>
          <div className="flex flex-wrap gap-2">
            {widen ? (
              <Button size="sm" onClick={() => setQuery({ ...query, range: widen, from: undefined, to: undefined })}>
                Widen to {RANGE_LABELS[widen].replace("last ", "")}
              </Button>
            ) : null}
            <Button variant="outline" size="sm" onClick={() => setQuery(clearFilters(query))}>
              Clear filters
            </Button>
          </div>
        </>
      ) : query.range === "30d" ? (
        <>
          <p className="text-body font-medium">No runs yet</p>
          <p className="text-body text-muted-foreground">Call a reasoner to see runs.</p>
          <Button asChild size="sm">
            <Link to="/playground">Open Playground</Link>
          </Button>
        </>
      ) : (
        <>
          <p className="text-body font-medium">No runs in range</p>
          {widen ? (
            <Button size="sm" onClick={() => setQuery({ ...query, range: widen, from: undefined, to: undefined })}>
              Widen to {RANGE_LABELS[widen].replace("last ", "")}
            </Button>
          ) : null}
        </>
      )}
    </div>
  ) : (
    <RunLogList
      ref={listRef}
      rows={keptRows}
      compact={!!openRow}
      total={total}
      activeIndex={activeIndex}
      openRunId={query.run}
      selected={selected}
      freshIds={freshIds}
      stale={dim || keptRows !== rows}
      now={now}
      hasMore={!!list.hasNextPage}
      loadingMore={list.isFetchingNextPage}
      onLoadMore={() => void list.fetchNextPage()}
      onActivate={setActiveIndex}
      onOpen={openRun}
      onOpenFull={openFull}
      runHref={runHref}
      p95={p95}
      withDate={window_.to.getTime() - window_.from.getTime() > DAY_MS}
      initialOffset={initialOffset}
      onToggleSelect={toggleSelect}
      onPrefetch={prefetch}
      onScrollTopChange={setAtTop}
      onHoverChange={setHovering}
      sort={query.sort}
      onSort={(sort) => setQuery({ ...query, sort, run: undefined })}
      onHoverRow={onHoverRow}
      footer={
        list.hasNextPage ? (
          <p className="flex h-10 items-center px-3 text-meta text-muted-foreground" role="status">
            {list.isFetchingNextPage ? "Loading…" : ""}
          </p>
        ) : rows.length > 0 ? (
          <p className="flex h-10 items-center px-3 text-meta text-muted-foreground">End of range</p>
        ) : null
      }
    />
  );

  const pill =
    newCount > 0 && canTail ? (
      paused ? (
        <div className="absolute left-1/2 top-2 z-20 flex -translate-x-1/2 items-center gap-1 rounded-full bg-card py-1 pl-3 pr-1 text-body shadow-float motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-top-1 motion-reduce:animate-in motion-reduce:fade-in-0 duration-fill">
          <Pause className="size-3.5 text-muted-foreground" aria-hidden />
          <span className="tabular-nums">
            Paused · {nf.format(newCount)}
            {pendingCount.capped ? "+" : ""} new
          </span>
          <Button
            variant="ghost"
            size="sm"
            className="h-8 gap-1 rounded-full"
            onClick={() => {
              setSelected(new Set());
              if (query.run) closeRun();
              if (pendingCount.n) {
                // More arrived than the tail held: start a fresh window that ends now.
                setPendingCount({ n: 0, capped: false });
                setReloads((n) => n + 1);
              } else {
                insert(pending);
                setPending([]);
              }
            }}
          >
            <Play className="size-3.5" aria-hidden />
            Resume
          </Button>
        </div>
      ) : !atTop || pendingCount.n ? (
        <Button
          size="sm"
          className="absolute left-1/2 top-2 z-20 h-8 -translate-x-1/2 gap-1.5 rounded-full shadow-float motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-top-1 duration-fill"
          onClick={() => {
            listRef.current?.scrollToTop();
            if (pendingCount.n) {
              setPendingCount({ n: 0, capped: false });
              setReloads((n) => n + 1);
            }
          }}
        >
          <ArrowUp className="size-3.5" aria-hidden />
          <span className="tabular-nums">
            {nf.format(newCount)}
            {pendingCount.capped ? "+" : ""} new {newCount === 1 ? "run" : "runs"}
          </span>
        </Button>
      ) : null
    ) : null;

  const bulkBar =
    selected.size > 0 ? (
      <div className="m-1 flex h-12 shrink-0 items-center gap-2 rounded-panel bg-field px-3 text-body" role="toolbar" aria-label="Selected runs">
        <span className="tabular-nums text-muted-foreground">{nf.format(selected.size)} selected</span>
        <span className="flex-1" />
        {selected.size === 2 ? (
          <Button
            variant="outline"
            size="sm"
           
            onClick={() => {
              const [a, b] = [...selected];
              navigate(`/runs/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
            }}
          >
            Compare
          </Button>
        ) : null}
        {runningSel.length ? (
          <Button
            variant="outline"
            size="sm"
           
            onClick={() => void bulk(runningSel, (r) => pauseMutation.mutateAsync(r.root_execution_id), "paused")}
          >
            Pause {runningSel.length > 1 ? nf.format(runningSel.length) : ""}
          </Button>
        ) : null}
        {pausedSel.length ? (
          <Button
            variant="outline"
            size="sm"
           
            onClick={() => void bulk(pausedSel, (r) => resumeMutation.mutateAsync(r.root_execution_id), "resumed")}
          >
            Resume {pausedSel.length > 1 ? nf.format(pausedSel.length) : ""}
          </Button>
        ) : null}
        {cancellable.length ? (
          <Button variant="outline" size="sm" className={cn(statusTone.error.fg)} onClick={() => setCancelOpen(true)}>
            {CANCEL_RUN_COPY.confirmLabel(cancellable.length)}
          </Button>
        ) : null}
        <Button variant="ghost" size="sm" onClick={() => setSelected(new Set())}>
          Clear
        </Button>
      </div>
    ) : null;

  const facetsLoading = hist.isLoading || hist.isPlaceholderData;
  const histError = hist.isError && !hist.data ? (hist.error as Error).message : undefined;
  const zoom = (factor: number) => commitDomain(zoomAt(domain, factor, factor < 1 ? 0.5 : 1, liveEdge(Date.now())));
  const iconButton = (label: string, onClick: () => void, icon: React.ReactNode) => (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="sm" className="size-7 p-0 text-muted-foreground" aria-label={label} onClick={onClick}>
          {icon}
        </Button>
      </TooltipTrigger>
      <TooltipContent className="text-meta">{label}</TooltipContent>
    </Tooltip>
  );
  const customFields =
    query.range === "custom" ? (
      <div className="mr-2 flex items-center gap-1.5 text-meta" role="group" aria-label="Custom range">
        {(["from", "to"] as const).map((edgeKey) => (
          <label key={edgeKey} className="flex items-center gap-1.5">
            <span className="text-muted-foreground">{edgeKey === "from" ? "From" : "to"}</span>
            <Input
              type="datetime-local"
              className="h-7 w-auto px-2 text-meta tabular-nums focus-visible:ring-0 focus-visible:ring-offset-0"
              value={toLocalInput(window_[edgeKey])}
              max={toLocalInput(new Date())}
              onChange={(e) => {
                const d = new Date(e.target.value);
                if (Number.isNaN(d.getTime())) return;
                const next = { from: window_.from, to: window_.to, [edgeKey]: d };
                if (next.from >= next.to) return;
                setQuery({ ...query, range: "custom", from: next.from.toISOString(), to: next.to.toISOString(), run: undefined });
              }}
            />
          </label>
        ))}
      </div>
    ) : null;
  const toolbar = (
    <div className="flex shrink-0 items-center gap-0.5">
      {customFields}
      <Button
        variant="ghost"
        size="sm"
        className={cn("h-7 px-2 text-meta", query.compare ? "bg-press text-foreground" : "text-muted-foreground")}
        aria-pressed={!!query.compare}
        onClick={() => setQuery({ ...query, compare: !query.compare || undefined })}
      >
        Compare
      </Button>
      {iconButton("Zoom out (−)", () => zoom(2), <ZoomOut className="size-4" />)}
      {iconButton("Zoom in (+)", () => zoom(0.5), <ZoomIn className="size-4" />)}
    </div>
  );

  const rangeControl = (
    <SegmentedControl
      size="sm"
      value={query.range}
      onValueChange={(v) =>
        v === "custom"
          ? // Custom starts from the window on screen; the fields below (or a brush) narrow it.
            setQuery({ ...query, range: "custom", from: window_.from.toISOString(), to: window_.to.toISOString(), run: undefined }, { push: true })
          : setQuery({ ...query, range: v as RangeKey, from: undefined, to: undefined, run: undefined }, { push: true })
      }
      options={RANGE_OPTIONS}
    />
  );
  const queryBar = (
    <QueryBar
      ref={queryInputRef}
      query={query}
      facets={facets}
      pins={pins}
      pinned={pinned}
      onChange={setQuery}
      onTogglePin={togglePin}
      onOpenPin={(p) => {
        setParams(new URLSearchParams(p.search), { replace: true });
      }}
      causeLabel={causeLabel}
    />
  );
  const timeline = (
    <RunTimeline
      domain={domain}
      data={hist.data}
      loading={hist.isLoading}
      error={histError}
      previous={query.compare ? prevHist.data : undefined}
      bus={bus}
      onCommit={commitDomain}
      toolbar={toolbar}
    />
  );
  const facetMenus = (
    <FacetButtons
      query={query}
      facets={facets}
      loading={facetsLoading}
      failed={hist.isError && !hist.data}
      onChange={setQuery}
      causes={causes}
      reasoners={reasonerStats}
    />
  );
  // The reasoner table is the unfiltered view's overview; a filter hands the room to the runs.
  const showReasoners = !isFiltered(query);
  const showFailing = !excludesFailures(query);
  const showLast = () => {
    const last = failures.data?.last_failure;
    if (!last) return;
    const at = Date.parse(last.at);
    const to = Math.min(Date.now(), at + 12 * 3_600_000);
    setQuery({ ...clearFilters(query), range: "custom", from: new Date(to - DAY_MS).toISOString(), to: new Date(to).toISOString(), cause: last.cause_id }, { push: true });
  };

  return (
    <TooltipProvider delayDuration={400} skipDelayDuration={300}>
      <div className="-mb-4 flex min-h-0 flex-1 flex-col gap-3 sm:-mb-6" onKeyDown={onKeyDown}>
        {header}
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <div className="min-w-0 flex-1">{queryBar}</div>
            {rangeControl}
          </div>
          {facetMenus}
          {stateLine}
        </div>
        <div ref={chartRef} className="flex flex-col gap-1.5">
          {timeline}
          <div className="pl-11">
            <RunOverview domain={overview} window={domain} data={overviewHist.data} failed={overviewHist.isError && !overviewHist.data} bus={bus} onCommit={commitDomain} />
          </div>
        </div>
        {/* The runs are the page: failures and reasoners fold to one line above them, open on demand. */}
        <SecondaryStrip
          folds={
            <>
              {/* A status filter with no failing status holds no failures: the block would list groups the runs don't have. */}
              {showFailing ? (
                <FailingSummary
                  data={failures.data}
                  loading={failures.isLoading}
                  error={failures.isError ? (failures.error as Error).message : undefined}
                  open={panel === "failing"}
                  onToggle={() => togglePanel("failing")}
                  onShowLast={showLast}
                />
              ) : null}
              {showReasoners ? (
                <ReasonersFold data={reasonerSummary.data} open={panel === "reasoners"} onToggle={() => togglePanel("reasoners")} />
              ) : null}
            </>
          }
          end={
            query.cause ? (
              <button
                type="button"
                className="h-7 rounded-md px-2 text-meta text-muted-foreground [@media(hover:hover)]:hover:bg-accent [@media(hover:hover)]:hover:text-foreground"
                onClick={() => setQuery({ ...query, cause: undefined, run: undefined })}
              >
                Clear cause
              </button>
            ) : null
          }
        >
          {showFailing && panel === "failing" ? (
            <FailingList
              data={failures.data}
              selected={query.cause}
              from={window_.from}
              to={window_.to}
              onSelect={(cause) => setQuery({ ...query, cause, run: undefined })}
            />
          ) : null}
          {showReasoners && panel === "reasoners" ? (
            <ReasonerTable
              data={reasonerSummary.data}
              now={now}
              onSelect={(r) => setQuery({ ...query, reasoner: [r.reasoner], agent: [r.agent], run: undefined })}
            />
          ) : null}
        </SecondaryStrip>
        <div ref={splitRef} className="flex min-h-[18rem] min-w-0 flex-1">
          <section aria-label="Run list" className="relative flex min-h-0 min-w-0 flex-1 flex-col" onClickCapture={rememberScroll}>
            {pill}
            {listBody}
            {bulkBar}
          </section>
          {openRow ? (
            <>
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize run panel"
                aria-valuenow={Math.round(panelPct)}
                aria-valuemin={28}
                aria-valuemax={65}
                tabIndex={0}
                className="group relative w-3 shrink-0 cursor-col-resize outline-none"
                onPointerDown={dragPanel}
                onKeyDown={(e) => {
                  if (e.key === "ArrowLeft") setPanelPct((p) => Math.min(65, p + 2));
                  if (e.key === "ArrowRight") setPanelPct((p) => Math.max(28, p - 2));
                }}
              >
                <span className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-transparent transition-colors duration-fill ease-lang group-hover:bg-foreground/30 group-focus-visible:w-0.5 group-focus-visible:bg-ring" />
              </div>
              <div className="min-h-0 shrink-0 overflow-hidden rounded-panel bg-well" style={{ width: `${panelPct}%` }}>
                <RunPeek
                  row={openRow}
                  onClose={closeRun}
                  onCopyLink={() => copyLink(openRow.run_id)}
                  onOpenFull={() => openFull(openRow)}
                  href={runHref(openRow)}
                  cause={causes.find((g) => g.id === query.cause)}
                  onShowCause={(id) => setQuery({ ...query, cause: id })}
                />
              </div>
            </>
          ) : null}
        </div>

        <AlertDialog open={cancelOpen} onOpenChange={setCancelOpen}>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>{CANCEL_RUN_COPY.title(cancellable.length)}</AlertDialogTitle>
              <AlertDialogDescription>{CANCEL_RUN_COPY.description}</AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>{CANCEL_RUN_COPY.keepLabel}</AlertDialogCancel>
              <AlertDialogAction
                onClick={() => void bulk(cancellable, (r) => cancelTree.mutateAsync({ workflowId: r.run_id }), "cancelled")}
              >
                {CANCEL_RUN_COPY.confirmLabel(cancellable.length)}
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      </div>
    </TooltipProvider>
  );
}
