import { getGlobalApiKey } from "./api";

/*
 * Traffic between versions of one node (/nodes/:id/traffic), per-arm comparison (/nodes/:id/traffic/compare and
 * /routes/:name/stats), routes (/routes) and the history of weight changes for both.
 */

const V2 = import.meta.env.VITE_API_V2_BASE_URL || "/api/ui/v2";

async function call<T>(method: string, url: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers = new Headers();
  const key = getGlobalApiKey();
  if (key) headers.set("X-API-Key", key);
  if (body !== undefined) headers.set("Content-Type", "application/json");
  const res = await fetch(url, { method, headers, signal, body: body === undefined ? undefined : JSON.stringify(body) });
  const json = (await res.json().catch(() => ({}))) as T & { error?: string; check?: SchemaCheck };
  if (!res.ok) {
    const err = new Error(json.error || `HTTP ${res.status}`) as Error & { check?: SchemaCheck; status?: number };
    err.check = json.check;
    err.status = res.status;
    throw err;
  }
  return json;
}

const enc = encodeURIComponent;

// ── Versions of one node ────────────────────────────────────────────────────────────────────────────

export type WeightSource = "default" | "code" | "control_plane" | "override";

export interface TrafficVersion {
  version: string;
  weight: number;
  code_weight: number | null;
  override_weight: number | null;
  weight_source: WeightSource;
  drift: boolean;
  traffic_share: number;
  routable: boolean;
  health_status: string;
  lifecycle_status: string;
  last_heartbeat?: string;
  registered_at: string;
  observed_executions: number;
}

export interface NodeTraffic {
  node: string;
  routing_mode: "run" | "random";
  multi_version: boolean;
  /** "even": no version has a weight set, so versions split evenly. "custom": an override or a code weight is set. */
  weights_mode?: "even" | "custom";
  total_weight: number;
  versions: TrafficVersion[];
  observed?: { window: string; since: string; total: number; unknown: number };
}

export function getNodeTraffic(node: string, signal?: AbortSignal): Promise<NodeTraffic> {
  return call<NodeTraffic>("GET", `${V2}/nodes/${enc(node)}/traffic`, undefined, signal);
}

export function putNodeTraffic(
  node: string,
  body: { weights: Record<string, number | null>; reason: string; actor?: string; allow_no_traffic?: boolean },
): Promise<NodeTraffic> {
  return call<NodeTraffic>("PUT", `${V2}/nodes/${enc(node)}/traffic`, body);
}

// ── Per-arm comparison ──────────────────────────────────────────────────────────────────────────────

export type CompareWindow = "1h" | "24h" | "7d";

export interface ArmBucket {
  start: string;
  runs: number;
  failed: number;
  p50_ms: number | null;
  p95_ms: number | null;
}

export interface ArmStats {
  /** The version (node compare) or arm id (route stats). */
  key: string;
  runs: number;
  failed: number;
  running: number;
  error_pct: number;
  p50_ms: number | null;
  p95_ms: number | null;
  per_minute: number;
  series: ArmBucket[];
  first_at?: string;
  last_at?: string;
}

export interface ArmStatsResult {
  from: string;
  to: string;
  bucket_seconds: number;
  window: CompareWindow;
  arms: ArmStats[];
  breached: string[];
  truncated: boolean;
}

export function getNodeCompare(node: string, window: CompareWindow, signal?: AbortSignal): Promise<ArmStatsResult> {
  return call<ArmStatsResult>("GET", `${V2}/nodes/${enc(node)}/traffic/compare?window=${window}`, undefined, signal);
}

// ── Routes ──────────────────────────────────────────────────────────────────────────────────────────

export type RouteStatus = "draft" | "live" | "paused";

export interface RouteArm {
  id: string;
  target: string;
  version?: string;
  weight: number;
}

export interface RouteArmView extends RouteArm {
  label: string;
  share: number;
  state: "ok" | "missing" | "offline";
  serving_versions: string[];
}

export interface SchemaFieldDiff {
  field: string;
  arms: Record<string, { type: string; required: boolean }>;
  status: "same" | "extra" | "conflict";
}

export interface SchemaCheck {
  compatible: boolean;
  fields: SchemaFieldDiff[];
  missing: string[];
}

export interface Route {
  name: string;
  description?: string;
  arms: RouteArmView[];
  stickiness: string;
  status: RouteStatus;
  guardrail?: { max_error_pct: number; min_runs: number };
  created_by: string;
  created_at: string;
  updated_at: string;
  check: SchemaCheck;
  endpoint: string;
  summary?: { runs: number; error_pct: number; p95_ms: number | null; last_at?: string };
  /** A node registered under this route's name prefix. shadowed: the node serves the exact name, so it wins. */
  conflict?: { node: string; shadowed: boolean; message: string };
}

export interface RouteTarget {
  target: string;
  node: string;
  reasoner: string;
  kind: "reasoner" | "skill";
  versions: string[];
  health: string;
  fields: string[];
}

export interface RouteWrite {
  name?: string;
  description?: string;
  arms?: RouteArm[];
  stickiness?: string;
  status?: RouteStatus;
  guardrail?: { max_error_pct: number; min_runs: number };
  reason?: string;
  actor?: string;
}

export function listRoutes(signal?: AbortSignal): Promise<{ routes: Route[] }> {
  return call("GET", `${V2}/routes`, undefined, signal);
}

export function getRoute(name: string, signal?: AbortSignal): Promise<Route> {
  return call("GET", `${V2}/routes/${enc(name)}`, undefined, signal);
}

export function createRoute(body: RouteWrite): Promise<Route> {
  return call("POST", `${V2}/routes`, body);
}

export function updateRoute(name: string, body: RouteWrite): Promise<Route> {
  return call("PUT", `${V2}/routes/${enc(name)}`, body);
}

export function getRouteTargets(signal?: AbortSignal): Promise<{ targets: RouteTarget[] }> {
  return call("GET", `${V2}/routes/targets`, undefined, signal);
}

export function checkRouteArms(arms: RouteArm[], signal?: AbortSignal): Promise<SchemaCheck> {
  return call("POST", `${V2}/routes/check`, { arms }, signal);
}

export function getRouteStats(name: string, window: CompareWindow, signal?: AbortSignal): Promise<ArmStatsResult> {
  return call("GET", `${V2}/routes/${enc(name)}/stats?window=${window}`, undefined, signal);
}

// ── History ─────────────────────────────────────────────────────────────────────────────────────────

export interface ChangeEntry {
  seq: number;
  at: string;
  kind: string;
  agent_node_id: string | null;
  actor: string;
  payload: Record<string, unknown>;
}

export function getRouteHistory(name: string, signal?: AbortSignal): Promise<{ items: ChangeEntry[] }> {
  return call("GET", `${V2}/routes/${enc(name)}/history`, undefined, signal);
}

export function getTrafficHistory(node: string, signal?: AbortSignal): Promise<{ items: ChangeEntry[] }> {
  return call("GET", `${V2}/nodes/${enc(node)}/traffic/history?limit=50`, undefined, signal);
}

/** The JSON a repo keeps to recreate a route (POST /api/ui/v2/routes). */
export function routeAsCode(r: Pick<Route, "name" | "description" | "stickiness" | "guardrail"> & { arms: RouteArm[] }): string {
  return JSON.stringify(
    {
      name: r.name,
      ...(r.description ? { description: r.description } : {}),
      arms: r.arms.map((a) => ({ id: a.id, target: a.target, ...(a.version ? { version: a.version } : {}), weight: a.weight })),
      stickiness: r.stickiness,
      ...(r.guardrail ? { guardrail: r.guardrail } : {}),
      status: "live",
    },
    null,
    2,
  );
}
