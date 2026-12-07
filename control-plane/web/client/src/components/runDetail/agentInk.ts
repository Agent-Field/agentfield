import { identityColors } from "@/components/kit/identity";
import type { TraceModel } from "./traceModel";

/** How many agent nodes the toolbar draws faces for before "+N". */
export const AGENT_HUES = 6;

/**
 * The line colour for an agent node: its own identity hue (kit/identity), the same one its face wears on the
 * Dashboard, Runs, Access and Agent nodes, so a colour points at one node on every screen.
 */
export function agentInk(_model: TraceModel, agent: string): string {
  return identityColors(agent).mark;
}
