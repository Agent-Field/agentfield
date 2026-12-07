import { getGlobalApiKey } from "./api";
import type { RunLogQuery, SortKey, TimeWindow } from "@/pages/runLog/runLogQuery";
import type { PolicyRefusalSource } from "@/components/runDetail/traceModel";

const API_V2_BASE_URL = import.meta.env.VITE_API_V2_BASE_URL || "/api/ui/v2";

/** One run in the log: its root call, with the whole run's step counts. */
export interface RunLogRow {
  run_id: string;
  root_execution_id: string;
  agent: string;
  reasoner: string;
  status: string;
  /** `status`, or "succeeded_with_blocks" for a succeeded run with blocked calls. */
  display_status?: string;
  /** Calls of this run that access policies refused or held. */
  blocked_calls?: number;
  status_reason?: string;
  error?: string;
  started_at: string;
  completed_at?: string;
  duration_ms?: number;
  steps: number;
  failed_steps: number;
  active_steps: number;
  /** Agent nodes the run touched, its root's first. */
  nodes?: string[];
  /** The root input's first top-level "_id" field. */
  input_key?: string;
  input_value?: string;
  /** Newest write to any step, while the run is active. */
  last_activity_at?: string;
  /** The version the root ran on; null when not recorded. */
  agent_version?: string | null;
  /** The route and arm the root came in through. */
  route?: string;
  route_arm?: string;
}

export interface RunLogPage {
  runs: RunLogRow[];
  next_cursor?: string;
  top_cursor?: string;
  /** The run an exact id in q names (run id or any execution id). */
  match?: string;
}

export interface RunLogTail {
  runs: RunLogRow[];
  count: number;
  capped: boolean;
  gap: boolean;
  top_cursor: string;
}

export interface RunLogBucket {
  start: string;
  counts: Record<string, number>;
  total: number;
}

export interface RunLogFacetValue {
  value: string;
  count: number;
}

export interface RunLogHistogram {
  from: string;
  to: string;
  bucket_seconds: number;
  buckets: RunLogBucket[];
  total: number;
  exact: boolean;
  source: "rollup" | "scan";
  facets: Record<string, RunLogFacetValue[]>;
}

export class RunLogError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "RunLogError";
    this.status = status;
  }
}

const SORT_PARAMS: Record<SortKey, { sort: string; order?: string }> = {
  newest: { sort: "started" },
  oldest: { sort: "started", order: "asc" },
  longest: { sort: "duration" },
  shortest: { sort: "duration", order: "asc" },
};

/** The filter params shared by the list, the tail and the histogram. */
export function runLogParams(q: RunLogQuery, w: TimeWindow): URLSearchParams {
  const p = new URLSearchParams();
  p.set("from", w.from.toISOString());
  p.set("to", w.to.toISOString());
  if (q.status.length) p.set("status", q.status.join(","));
  if (q.agent.length) p.set("agent", q.agent.join(","));
  if (q.reasoner.length) p.set("reasoner", q.reasoner.join(","));
  if (q.text) p.set("q", q.text);
  if (q.cause) p.set("cause", q.cause);
  if (q.minMs !== undefined) p.set("min_duration_ms", String(q.minMs));
  if (q.maxMs !== undefined) p.set("max_duration_ms", String(q.maxMs));
  if (q.version?.length) p.set("version", q.version.join(","));
  if (q.route?.length) p.set("route", q.route.join(","));
  return p;
}

async function get<T>(path: string, params: URLSearchParams, signal?: AbortSignal): Promise<T> {
  const headers = new Headers();
  const key = getGlobalApiKey();
  if (key) headers.set("X-API-Key", key);
  let res: Response;
  try {
    res = await fetch(`${API_V2_BASE_URL}${path}?${params}`, { headers, signal });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new RunLogError("Couldn't reach the control plane. Check the connection.", 0);
  }
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    const reason =
      res.status === 504
        ? "The run store didn't answer in time."
        : body.error
          ? `The run store refused the query: ${body.error}.`
          : `The run store answered ${res.status}.`;
    throw new RunLogError(reason, res.status);
  }
  return (await res.json()) as T;
}

export function fetchRunLogPage(
  q: RunLogQuery,
  w: TimeWindow,
  cursor: string | undefined,
  limit: number,
  signal?: AbortSignal,
): Promise<RunLogPage> {
  const p = runLogParams(q, w);
  const s = SORT_PARAMS[q.sort];
  p.set("sort", s.sort);
  if (s.order) p.set("order", s.order);
  p.set("limit", String(limit));
  if (cursor) p.set("cursor", cursor);
  return get<RunLogPage>("/run-log", p, signal);
}

export function fetchRunLogTail(
  q: RunLogQuery,
  w: TimeWindow,
  after: string,
  signal?: AbortSignal,
): Promise<RunLogTail> {
  const p = runLogParams(q, w);
  p.delete("to");
  p.set("after", after);
  p.set("limit", "100");
  return get<RunLogTail>("/run-log/tail", p, signal);
}

export function fetchRunLogHistogram(
  q: RunLogQuery,
  w: TimeWindow,
  bars: number,
  signal?: AbortSignal,
): Promise<RunLogHistogram> {
  const p = runLogParams(q, w);
  p.set("bars", String(bars));
  return get<RunLogHistogram>("/run-log/histogram", p, signal);
}

/** One cause: failed and timed-out runs with the same masked error. */
export interface FailureGroup {
  id: string;
  cause: string;
  example: string;
  count: number;
  failed: number;
  timed_out: number;
  reasoners: RunLogFacetValue[];
  agents: RunLogFacetValue[];
  first_seen: string;
  last_seen: string;
  latest_run_id: string;
  last_24h: number;
  prev_24h: number;
  spark?: number[];
}

export interface RunLogFailures {
  from: string;
  to: string;
  groups: FailureGroup[];
  total: number;
  exact: boolean;
  last_failure?: {
    run_id: string;
    agent: string;
    reasoner: string;
    status: string;
    cause_id: string;
    cause: string;
    at: string;
  };
}

/** Failure groups for the window; the cause and status filters are left out so every group shows. */
export function fetchRunLogFailures(q: RunLogQuery, w: TimeWindow, bars: number, signal?: AbortSignal): Promise<RunLogFailures> {
  const p = runLogParams({ ...q, cause: undefined, status: [] }, w);
  p.set("bars", String(bars));
  return get<RunLogFailures>("/run-log/failures", p, signal);
}

export interface ReasonerSummary {
  reasoner: string;
  agent: string;
  runs: number;
  failed: number;
  timed_out: number;
  running: number;
  spark: number[];
  spark_failed: number[];
  last_run_at?: string;
  p50_ms?: number;
  p95_ms?: number;
  duration_sample: number;
  steps_p50: number;
  nodes: string[];
  nodes_min: number;
  nodes_max: number;
  shape_sample: number;
}

export interface RunLogReasoners {
  from: string;
  to: string;
  bucket_seconds: number;
  reasoners: ReasonerSummary[];
  source: "rollup" | "scan";
  exact: boolean;
  truncated: boolean;
  /** "rollup": p50/p95 over every finished run in range; "sample": over the newest 200. */
  duration_source?: "rollup" | "sample";
}

/** Each entry reasoner over the window; the reasoner filter is left out so every row shows. */
export function fetchRunLogReasoners(q: RunLogQuery, w: TimeWindow, bars: number, signal?: AbortSignal): Promise<RunLogReasoners> {
  const p = new URLSearchParams();
  p.set("from", w.from.toISOString());
  p.set("to", w.to.toISOString());
  if (q.agent.length) p.set("agent", q.agent.join(","));
  p.set("bars", String(bars));
  return get<RunLogReasoners>("/run-log/reasoners", p, signal);
}

/** One structured log line a call of the run emitted. */
export interface RunLogLine {
  event_id: number;
  at: string;
  level: string;
  source: string;
  event_type?: string;
  message: string;
  execution_id: string;
  agent_node_id: string;
  reasoner?: string;
  error_category?: string;
}

export interface RunLogLinesPage {
  run_id: string;
  lines: RunLogLine[];
  /** Set when the page is full: more lines follow. */
  next_cursor?: string;
}

/** Every call's log lines of one run, oldest first, one page at a time. */
export function fetchRunLogLines(runId: string, after: string | undefined, signal?: AbortSignal): Promise<RunLogLinesPage> {
  const p = new URLSearchParams();
  p.set("limit", "5000");
  if (after) p.set("after", after);
  return get<RunLogLinesPage>(`/runs/${encodeURIComponent(runId)}/log-lines`, p, signal);
}

export interface RunAccessDecisionsPage {
  items: PolicyRefusalSource[];
}

/** The access-policy decisions that refused or held calls of one run, newest first. */
export function fetchRunAccessDecisions(runId: string, signal?: AbortSignal): Promise<RunAccessDecisionsPage> {
  const p = new URLSearchParams();
  p.set("limit", "500");
  return get<RunAccessDecisionsPage>(`/runs/${encodeURIComponent(runId)}/access-decisions`, p, signal);
}
