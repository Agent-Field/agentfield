import { getGlobalApiKey } from "./api";
import { RunLogError, type RunLogHistogram } from "./runLogApi";

const API_V2_BASE_URL = import.meta.env.VITE_API_V2_BASE_URL || "/api/ui/v2";

/** One structured line any node emitted. */
export interface LogLine {
  event_id: number;
  at: string;
  level: string;
  source: string;
  event_type?: string;
  message: string;
  run_id?: string;
  execution_id: string;
  parent_execution_id?: string;
  agent_node_id: string;
  reasoner?: string;
  error_category?: string;
  /** The line's attributes as a JSON object string. */
  attributes?: string;
  sdk_language?: string;
  attempt?: number;
  span_id?: string;
  step_id?: string;
  system_generated?: boolean;
}

export interface LogPage {
  from: string;
  to: string;
  lines: LogLine[];
  next_cursor?: string;
  /** A text or pattern read stopped at its scan cap; next_cursor resumes below it. */
  capped: boolean;
  /** Where a tail starts (first page) or continues (tail). */
  last_event?: number;
  took_ms?: number;
}

export interface LogHistogram extends RunLogHistogram {
  latest_at?: string;
}

export interface LogPattern {
  id: string;
  pattern: string;
  example: string;
  count: number;
  levels: Record<string, number>;
  nodes: { value: string; count: number }[];
  first_seen: string;
  last_seen: string;
  spark: number[];
  last_event_id: number;
}

export interface LogPatterns {
  from: string;
  to: string;
  patterns: LogPattern[];
  sampled: number;
  exact: boolean;
}

export interface LogContext {
  line: LogLine;
  scope: "execution" | "node";
  before: LogLine[];
  after: LogLine[];
}

/** The filters every logs read shares, as the API spells them. */
export interface LogFilter {
  from: Date;
  to: Date;
  node: string[];
  reasoner: string[];
  level: string[];
  version: string[];
  status: string[];
  run?: string;
  execution?: string;
  text?: string;
  pattern?: string;
}

export function logParams(f: LogFilter): URLSearchParams {
  const p = new URLSearchParams();
  p.set("from", f.from.toISOString());
  p.set("to", f.to.toISOString());
  if (f.node.length) p.set("node", f.node.join(","));
  if (f.reasoner.length) p.set("reasoner", f.reasoner.join(","));
  if (f.level.length) p.set("level", f.level.join(","));
  if (f.version.length) p.set("version", f.version.join(","));
  if (f.status.length) p.set("status", f.status.join(","));
  if (f.run) p.set("run", f.run);
  if (f.execution) p.set("execution", f.execution);
  if (f.text) p.set("q", f.text);
  if (f.pattern) p.set("pattern", f.pattern);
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
    throw new RunLogError("Couldn't reach the control plane.", 0);
  }
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    const reason = res.status === 504 ? "The log store timed out." : body.error ? `Refused: ${body.error}.` : `The log store answered ${res.status}.`;
    throw new RunLogError(reason, res.status);
  }
  return (await res.json()) as T;
}

export function fetchLogPage(f: LogFilter, cursor: string | undefined, limit: number, signal?: AbortSignal): Promise<LogPage> {
  const p = logParams(f);
  p.set("limit", String(limit));
  if (cursor) p.set("cursor", cursor);
  return get<LogPage>("/logs", p, signal);
}

/** Lines stored after an event id, oldest first. The window does not apply. */
export function fetchLogTail(f: LogFilter, afterEvent: number, signal?: AbortSignal): Promise<LogPage> {
  const p = logParams(f);
  p.set("after_event", String(afterEvent));
  p.set("limit", "500");
  return get<LogPage>("/logs", p, signal);
}

export function fetchLogHistogram(f: LogFilter, bars: number, signal?: AbortSignal): Promise<LogHistogram> {
  const p = logParams(f);
  p.set("bars", String(bars));
  return get<LogHistogram>("/logs/histogram", p, signal);
}

export function fetchLogPatterns(f: LogFilter, bars: number, signal?: AbortSignal): Promise<LogPatterns> {
  const p = logParams(f);
  p.set("bars", String(bars));
  return get<LogPatterns>("/logs/patterns", p, signal);
}

export function fetchLogContext(eventId: number, scope: "execution" | "node", n: number, signal?: AbortSignal): Promise<LogContext> {
  const p = new URLSearchParams({ scope, n: String(n) });
  return get<LogContext>(`/logs/context/${eventId}`, p, signal);
}
