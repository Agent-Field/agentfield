import type { AgentNodeSummary } from "@/types/agentfield";
import type { NodeLoadRow } from "@/services/nodeProfileApi";
import { failRate } from "@/pages/dashboard/devDashboard";
import { heartbeatAgeMs, type NodeHealth } from "@/utils/nodeHealth";

/*
 * The agent node pages' reading of their data, as pure functions: a node's rank on the list (failing first), the
 * list's filters, rpm text and the call snippets the header copies.
 */

export type NodeShow = "all" | "failing" | "down" | "idle";

export type ListNode = {
  node: AgentNodeSummary;
  health: NodeHealth;
  load?: NodeLoadRow;
  registeredAt?: string;
};

export function badRuns(l?: Pick<NodeLoadRow, "failed" | "timed_out">): number {
  return l ? l.failed + l.timed_out : 0;
}

export function isDown(n: ListNode): boolean {
  return n.health.key !== "ready";
}

export function isFailing(n: ListNode): boolean {
  return badRuns(n.load) > 0;
}

export function isIdle(n: ListNode): boolean {
  return !n.load?.runs;
}

/** Not ready first (worst state first), then most failed runs, then most runs, then name. */
export function byImpact(a: ListNode, b: ListNode): number {
  const da = isDown(a) ? a.health.rank : 99;
  const db = isDown(b) ? b.health.rank : 99;
  return da - db || badRuns(b.load) - badRuns(a.load) || (b.load?.runs ?? 0) - (a.load?.runs ?? 0) || a.node.id.localeCompare(b.node.id);
}

export function matchesNode(n: ListNode, q: string): boolean {
  const t = q.trim().toLowerCase();
  if (!t) return true;
  return [n.node.id, n.node.version ?? "", n.health.label, n.node.base_url ?? "", n.node.deployment_type ?? ""].some((v) => v.toLowerCase().includes(t));
}

export function showFilter(show: NodeShow): (n: ListNode) => boolean {
  if (show === "failing") return isFailing;
  if (show === "down") return isDown;
  if (show === "idle") return isIdle;
  return () => true;
}

/** Runs per minute: whole above 10, one place above 1, two below, and "<0.01" for a trickle. */
export function rpmText(runs: number, minutes: number): string {
  if (!runs || minutes <= 0) return "0";
  const rpm = runs / minutes;
  if (rpm >= 10) return Math.round(rpm).toLocaleString();
  if (rpm >= 1) return rpm.toFixed(1);
  if (rpm >= 0.005) return rpm.toFixed(2);
  return "<0.01";
}

export function errText(l?: NodeLoadRow): string {
  return l?.runs ? failRate(badRuns(l), l.runs) : "";
}

export function beatAge(node: AgentNodeSummary, now: number): number | null {
  return heartbeatAgeMs(node, now);
}

/** A `curl` that runs one reasoner through the control plane. */
export function curlFor(origin: string, nodeId: string, reasoner: string): string {
  return `curl -X POST '${origin}/api/v1/execute/${nodeId}.${reasoner}' \\\n  -H 'Content-Type: application/json' \\\n  -H 'X-API-Key: YOUR_API_KEY' \\\n  -d '{"input": {}}'`;
}

/** The SDK call for one reasoner from another agent. */
export function sdkCallFor(nodeId: string, reasoner: string): string {
  return `await app.call("${nodeId}.${reasoner}", **payload)`;
}

/** "python · SDK 0.1.146" from the node's deployment metadata. */
export function runtimeText(meta?: { platform?: string; tags?: { sdk_version?: string; language?: string } }): string {
  if (!meta) return "";
  const lang = meta.tags?.language || meta.platform || "";
  const sdk = meta.tags?.sdk_version ? `SDK ${meta.tags.sdk_version.replace(/-rc\.\d+$/, "")}` : "";
  return [lang, sdk].filter(Boolean).join(" · ");
}

export const LOG_LEVELS = ["error", "warn", "info", "debug"] as const;
export type LogLevel = (typeof LOG_LEVELS)[number];

/** warning → warn, fatal/critical → error, trace → debug; anything unknown reads as info. */
export function logLevel(raw: string): LogLevel {
  const l = raw.toLowerCase();
  if (l.startsWith("err") || l === "fatal" || l === "critical") return "error";
  if (l.startsWith("warn")) return "warn";
  if (l === "debug" || l === "trace") return "debug";
  return "info";
}

/** Server level filter for a picked level: warn also asks for "warning". */
export function levelQuery(level: LogLevel | "all"): string[] | undefined {
  if (level === "all") return undefined;
  if (level === "warn") return ["warn", "warning"];
  if (level === "error") return ["error", "fatal", "critical"];
  return [level];
}
