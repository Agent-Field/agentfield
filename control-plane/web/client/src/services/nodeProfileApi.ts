import { getGlobalApiKey } from "./api";
import type { DevWindow } from "./dashboardService";

/*
 * The agent node pages' reads beyond the developer dashboard: per-node load for the list, and for one node its log
 * lines, callers and callees, stored registrations and DID.
 */

const V1 = import.meta.env.VITE_API_BASE_URL || "/api/ui/v1";
const V2 = import.meta.env.VITE_API_V2_BASE_URL || "/api/ui/v2";

async function get<T>(url: string, signal?: AbortSignal): Promise<T> {
  const headers = new Headers();
  const key = getGlobalApiKey();
  if (key) headers.set("X-API-Key", key);
  const res = await fetch(url, { headers, signal });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

const node = (id: string) => encodeURIComponent(id);

export interface NodeLoadRow {
  node: string;
  runs: number;
  failed: number;
  timed_out: number;
  reasoners: number;
  last_run_at?: string;
  cells: { runs: number; failed: number }[];
  p50_ms?: number;
  p95_ms?: number;
  p99_ms?: number;
}

export interface NodeLoad {
  window: DevWindow;
  from: string;
  to: string;
  latency: "rollup" | "none";
  bucket_seconds: number;
  nodes: NodeLoadRow[];
  /** Each node's newest registration (the only deploy record kept). */
  registered: Record<string, string>;
}

export function getNodeLoad(window: DevWindow, signal?: AbortSignal): Promise<NodeLoad> {
  return get<NodeLoad>(`${V2}/nodes/load?window=${window}`, signal);
}

export interface NodeLogLine {
  event_id: number;
  at: string;
  level: string;
  source: string;
  event_type?: string;
  message: string;
  run_id?: string;
  execution_id: string;
  reasoner?: string;
  error_category?: string;
}

export interface NodeLogPage {
  lines: NodeLogLine[];
  next_cursor?: string;
}

export function getNodeLogLines(
  id: string,
  q: { from: string; to: string; levels?: string[]; search?: string; before?: string; limit?: number },
  signal?: AbortSignal,
): Promise<NodeLogPage> {
  const p = new URLSearchParams({ from: q.from, to: q.to });
  if (q.levels?.length) p.set("level", q.levels.join(","));
  if (q.search?.trim()) p.set("q", q.search.trim());
  if (q.before) p.set("before", q.before);
  if (q.limit) p.set("limit", String(q.limit));
  return get<NodeLogPage>(`${V2}/nodes/${node(id)}/log-lines?${p}`, signal);
}

export interface NodePeer {
  node: string;
  calls: number;
  failed: number;
}

export function getNodePeers(id: string, from: string, to: string, signal?: AbortSignal): Promise<{ callers: NodePeer[]; callees: NodePeer[] }> {
  return get(`${V2}/nodes/${node(id)}/peers?${new URLSearchParams({ from, to })}`, signal);
}

export interface NodeVersion {
  version: string;
  registered_at: string;
  last_heartbeat?: string;
  lifecycle_status: string;
  health_status: string;
  traffic_weight: number;
  instance_id?: string;
  reasoners: number;
  skills: number;
}

export function getNodeVersions(id: string, signal?: AbortSignal): Promise<{ versions: NodeVersion[] }> {
  return get(`${V2}/nodes/${node(id)}/versions`, signal);
}

export function getNodeDID(id: string, signal?: AbortSignal): Promise<{ did?: string; did_web?: string }> {
  return get(`${V1}/nodes/${node(id)}/did`, signal);
}
