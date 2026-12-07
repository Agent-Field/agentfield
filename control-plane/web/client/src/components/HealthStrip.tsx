import { RefreshCw } from "lucide-react";
import { Link } from "react-router";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useLLMHealth, useQueueStatus, useAgents } from "@/hooks/queries";
import { useSSESync } from "@/hooks/useSSEQuerySync";
import { cn } from "@/lib/utils";
import type { AgentNodeSummary } from "@/types/agentfield";
import { nodeHealth } from "@/utils/nodeHealth";

/**
 * The header's system line, quiet unless something is wrong: agent nodes ready, work running, whether updates are
 * live. What this control plane has not configured (LLM health checks, concurrency limits) is left out rather than
 * shown as degraded; the Dashboard says it once.
 */
export function HealthStrip({ className }: { className?: string }) {
  const llm = useLLMHealth().data;
  const queue = useQueueStatus().data;
  const agents = useAgents().data;
  const { execConnected, reconnecting, refreshAllLiveQueries } = useSSESync();

  const nodes: AgentNodeSummary[] = agents?.nodes ?? [];
  const total = agents?.count ?? nodes.length;
  const now = Date.now();
  // The same "ready" the Dashboard and Agent nodes count, from the shared node-health model.
  const online = nodes.filter((n) => nodeHealth(n, now).key === "ready").length;
  const llmDown = llm?.enabled ? !llm.healthy || llm.endpoints.some((e) => !e.healthy) : false;
  const running = queue?.enabled ? queue.total_running : 0;
  const live = execConnected ? "Live" : reconnecting ? "Reconnecting" : "Disconnected";

  return (
    <TooltipProvider delayDuration={500}>
      <div className={cn("flex items-center gap-3 text-meta text-muted-foreground", className)}>
        {llmDown ? (
          <Link to="/settings" className="font-medium text-status-error hover:underline">
            LLM endpoint down
          </Link>
        ) : null}
        <Link to="/agents" className={cn("hidden whitespace-nowrap hover:text-foreground sm:inline", online < total && "text-foreground")}>
          <span className="af-figure">{online}</span> of <span className="af-figure">{total}</span> agent nodes ready
        </Link>
        {running > 0 ? (
          <span className="af-figure hidden whitespace-nowrap md:inline">{running} running</span>
        ) : null}
        <Tooltip>
          <TooltipTrigger asChild>
            <span className="inline-flex items-center gap-1.5 whitespace-nowrap" tabIndex={0}>
              <span
                aria-hidden
                className={cn(
                  "size-1.5 rounded-full",
                  execConnected ? "bg-ok" : reconnecting ? "bg-gold motion-safe:animate-pulse" : "bg-faint",
                )}
              />
              {live}
            </span>
          </TooltipTrigger>
          <TooltipContent>
            {execConnected
              ? "Runs and steps update as they happen."
              : "Live updates stopped. Lists refresh every few seconds instead."}
          </TooltipContent>
        </Tooltip>
        {!execConnected ? (
          <button
            type="button"
            onClick={() => refreshAllLiveQueries()}
            className="af-btn"
            data-size="sm"
            aria-label="Refresh data"
          >
            <RefreshCw aria-hidden />
            Refresh
          </button>
        ) : null}
      </div>
    </TooltipProvider>
  );
}
