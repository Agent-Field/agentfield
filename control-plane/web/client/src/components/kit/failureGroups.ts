import type { DevWindow, FailureGroup } from "@/services/dashboardService";

/*
 * What counts as a failing run, a new or rising failure group, and the Runs link a group opens. Shared by the
 * Developer dashboard and node detail through ErrorGroups.
 */

export const FAILING = ["failed", "timeout"];

/** A failure group is new when it first showed in the last day, and rising when the last day doubled the day before. */
export type GroupTrend = "new" | "rising" | null;

export const RISING_MIN = 10;

export function groupTrend(g: Pick<FailureGroup, "first_seen" | "last_24h" | "prev_24h">, now: number): GroupTrend {
  const last = g.last_24h;
  if (last === 0) return null;
  if (Date.parse(g.first_seen) >= now - 24 * 3_600_000) return "new";
  const prev = g.prev_24h;
  if (last >= RISING_MIN && last >= 2 * prev) return "rising";
  return null;
}

/** A link into Runs with the dashboard's window and the given filters. */
export function runsLink(window: DevWindow, params: Record<string, string | undefined>): string {
  const p = new URLSearchParams({ range: window });
  for (const [k, v] of Object.entries(params)) if (v) p.set(k, v);
  return `/runs?${p}`;
}
