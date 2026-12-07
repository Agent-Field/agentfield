import { CirclePause, CirclePlay, PencilLine } from "lucide-react";
import type { Route, RouteStatus } from "@/services/trafficApi";

/* Small shared pieces of the Routes pages: the status chip, stickiness words, call snippets. */

export function RouteStatusChip({ status }: { status: RouteStatus }) {
  if (status === "live")
    return (
      <span className="af-status-chip" data-tone="ok">
        <CirclePlay aria-hidden />
        Live
      </span>
    );
  if (status === "paused")
    return (
      <span className="af-status-chip" data-tone="warning" title="Every call goes to arm A">
        <CirclePause aria-hidden />
        Paused · all to A
      </span>
    );
  return (
    <span className="af-status-chip" data-tone="neutral" title="Not callable until launched">
      <PencilLine aria-hidden />
      Draft
    </span>
  );
}

export function stickyLabel(s: string): string {
  return s.startsWith("key:") ? `per ${s.slice(4)}` : "per run";
}

export function routeCurl(origin: string, name: string, fields: string[]): string {
  const input = Object.fromEntries(fields.slice(0, 3).map((f) => [f, "…"]));
  return `curl -X POST ${origin}/api/v1/execute/${name} \\\n  -H "Content-Type: application/json" -H "X-API-Key: $AGENTFIELD_API_KEY" \\\n  -d '${JSON.stringify({ input })}'`;
}

export function routeSdk(name: string): string {
  return `result = await app.call("${name}", input={...})`;
}

export function runsForRoute(name: string, arm?: string): string {
  return `/runs?list=1&route=${encodeURIComponent(arm ? `${name}:${arm}` : name)}`;
}

export type { Route };
