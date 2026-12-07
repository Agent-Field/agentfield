import type { WorkflowDAGLightweightNode } from "@/types/workflows";
import { normalizeExecutionStatus } from "@/utils/status";

/**
 * The step a run restarts from: its first failed, timed-out or cancelled step, so earlier
 * successful calls replay; the root when nothing failed or the graph is not loaded yet.
 */
export function restartTargetId(timeline: WorkflowDAGLightweightNode[] | undefined, rootExecutionId: string): string {
  const failed = timeline?.find((node) => {
    const status = normalizeExecutionStatus(node.status);
    return status === "failed" || status === "timeout" || status === "cancelled";
  });
  return failed?.execution_id || rootExecutionId;
}
