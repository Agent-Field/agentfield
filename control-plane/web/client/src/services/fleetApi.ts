import { getGlobalApiKey } from "./api";
import type { DevWindow } from "./dashboardService";
import type { FleetEdgeIn, FleetNodeIn } from "@/components/graph/fleetGraphModel";

/* The fleet map's read: which agent nodes call which, over a window (GET /api/ui/v2/fleet/calls). */

const V2 = import.meta.env.VITE_API_V2_BASE_URL || "/api/ui/v2";

export interface FleetCalls {
  from: string;
  to: string;
  run_sample: number;
  runs: number;
  calls: number;
  /** The window held more runs than the sample read. */
  sampled: boolean;
  nodes: FleetNodeIn[];
  edges: FleetEdgeIn[];
}

const HOURS: Record<DevWindow, number> = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30 };

export async function getFleetCalls(window: DevWindow, signal?: AbortSignal): Promise<FleetCalls> {
  const to = new Date();
  const from = new Date(to.getTime() - HOURS[window] * 3_600_000);
  const q = new URLSearchParams({ from: from.toISOString(), to: to.toISOString() });
  const headers = new Headers();
  const key = getGlobalApiKey();
  if (key) headers.set("X-API-Key", key);
  const res = await fetch(`${V2}/fleet/calls?${q}`, { headers, signal });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json() as Promise<FleetCalls>;
}
