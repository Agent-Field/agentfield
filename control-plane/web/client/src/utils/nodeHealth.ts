import type { AgentNodeSummary } from "@/types/agentfield";
import { isNodeOnline, normalizeLifecycleStatus } from "@/utils/lifecycle-status";

/*
 * One answer to "is this node working?", from the two signals the control plane keeps apart:
 *   - the heartbeat, which the node sends to the control plane (last_heartbeat);
 *   - the health check, which the control plane makes to the node's base URL (health_status / lifecycle_status).
 * A node can send heartbeats while the control plane cannot reach it. Calling that "Offline" beside "heartbeat now"
 * contradicts itself, so it is "Unreachable", and only a node whose heartbeats stopped is "Offline".
 */

export type NodeHealthKey =
  | "unreachable"
  | "offline"
  | "degraded"
  | "waiting"
  | "starting"
  | "stopped"
  | "unknown"
  | "ready";

export type NodeHealthTone = "error" | "warning" | "gold" | "neutral" | "ok";

export interface NodeHealth {
  key: NodeHealthKey;
  label: string;
  tone: NodeHealthTone;
  /** Lower sorts first: what needs someone comes before what is fine. */
  rank: number;
}

/** A heartbeat older than this means the node stopped sending them. The SDK beats every few seconds. */
export const FRESH_HEARTBEAT_MS = 60_000;

const HEALTH: Record<NodeHealthKey, Omit<NodeHealth, "key">> = {
  unreachable: { label: "Unreachable", tone: "error", rank: 0 },
  offline: { label: "Offline", tone: "error", rank: 1 },
  degraded: { label: "Degraded", tone: "warning", rank: 2 },
  waiting: { label: "Waiting for approval", tone: "gold", rank: 3 },
  starting: { label: "Starting", tone: "neutral", rank: 4 },
  stopped: { label: "Stopped", tone: "neutral", rank: 5 },
  unknown: { label: "Not reported", tone: "neutral", rank: 6 },
  ready: { label: "Ready", tone: "ok", rank: 7 },
};

export const HEALTH_ORDER = (Object.keys(HEALTH) as NodeHealthKey[]).sort((a, b) => HEALTH[a].rank - HEALTH[b].rank);

export function healthOf(key: NodeHealthKey): NodeHealth {
  return { key, ...HEALTH[key] };
}

export function heartbeatAgeMs(node: Pick<AgentNodeSummary, "last_heartbeat">, now: number): number | null {
  if (!node.last_heartbeat) return null;
  const t = new Date(node.last_heartbeat).getTime();
  return Number.isNaN(t) ? null : Math.max(0, now - t);
}

export function nodeHealth(node: AgentNodeSummary, now: number): NodeHealth {
  const lifecycle = String(node.lifecycle_status ?? "");
  if (lifecycle === "pending_approval") return healthOf("waiting");
  const status = normalizeLifecycleStatus(node.lifecycle_status || node.health_status);
  if (status === "degraded") return healthOf("degraded");
  if (status === "starting") return healthOf("starting");
  if (isNodeOnline(node)) return healthOf("ready");
  if (status === "stopped") return healthOf("stopped");
  if (status === "unknown" && !node.last_heartbeat) return healthOf("unknown");
  // Serverless nodes never heartbeat; for them the health check is the only signal.
  const age = heartbeatAgeMs(node, now);
  if (node.deployment_type !== "serverless" && age !== null && age <= FRESH_HEARTBEAT_MS) return healthOf("unreachable");
  return healthOf("offline");
}

/** What a group of nodes in one state has in common, said once on the group instead of on every row. */
export function healthReason(key: NodeHealthKey, count: number): string {
  const one = count === 1;
  switch (key) {
    case "unreachable":
      return one
        ? "Sends heartbeats, but the control plane can't reach it at its base URL. Calls to it are refused until it answers."
        : "They send heartbeats, but the control plane can't reach them at their base URLs. Calls to them are refused until they answer.";
    case "offline":
      return one ? "No heartbeat in the last minute." : "No heartbeats in the last minute.";
    case "degraded":
      return "Answering, with a failing health check.";
    case "waiting":
      return one ? "Registered, and held until its tags are approved." : "Registered, and held until their tags are approved.";
    case "starting":
      return "Registered and starting up.";
    case "stopped":
      return "Not running. Restart starts it again.";
    case "unknown":
      return "No health reported yet.";
    case "ready":
      return "";
  }
}

/** Tags the node asked for that are not granted yet; granted-and-requested is one fact, shown once. */
export function waitingTags(summary?: { approved_tags?: string[] | null; proposed_tags?: string[] | null }): string[] {
  const granted = summary?.approved_tags ?? [];
  return (summary?.proposed_tags ?? []).filter((t) => !granted.includes(t));
}

export function endpointSummary(node: Pick<AgentNodeSummary, "reasoner_count" | "skill_count" | "session_count">): string {
  const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const parts = [
    node.reasoner_count ? plural(node.reasoner_count, "reasoner") : "",
    node.skill_count ? plural(node.skill_count, "skill") : "",
    node.session_count ? plural(node.session_count, "session") : "",
  ].filter(Boolean);
  return parts.length ? parts.join(" · ") : "No endpoints";
}
