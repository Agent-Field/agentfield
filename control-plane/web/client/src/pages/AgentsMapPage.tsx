import { useMemo } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useAgents } from "@/hooks/queries";
import { EmptyState, ErrorState, PageHeader, SkelRows } from "@/components/kit/Kit";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { FleetMap } from "@/components/WorkflowDAG/FleetMap";
import { getFleetCalls } from "@/services/fleetApi";
import type { DevWindow } from "@/services/dashboardService";
import { isDevWindow, WINDOWS, windowWords } from "@/pages/dashboard/devDashboard";

/* Agent nodes › Map: who calls whom across the fleet, over the same windows as the list. */
export function AgentsMapPage() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const raw = params.get("window");
  const window: DevWindow = isDevWindow(raw) ? raw : "24h";
  const agents = useAgents({ refetchInterval: 60_000 });
  const fleet = useQuery({
    queryKey: ["fleet-calls", window],
    queryFn: ({ signal }) => getFleetCalls(window, signal),
    placeholderData: keepPreviousData,
    refetchInterval: 60_000,
  });
  const registered = useMemo(() => (agents.data?.nodes ?? []).map((n) => n.id), [agents.data?.nodes]);
  const d = fleet.data;

  return (
    <div className="mx-auto flex min-h-0 w-full max-w-7xl flex-1 flex-col gap-3">
      <PageHeader
        title={
          <span className="flex items-baseline gap-2">
            <Link to={`/agents?window=${window}`} className="text-muted-foreground hover:text-foreground">
              Agent nodes
            </Link>
            <span className="text-muted-foreground" aria-hidden>
              ›
            </span>
            Map
          </span>
        }
        meta={
          d
            ? [
                <span key="r" className="af-figure">
                  {d.runs.toLocaleString()} runs, {d.calls.toLocaleString()} calls, {windowWords(window)}
                </span>,
                d.sampled ? (
                  <span key="s" title={`The window held more runs; the map reads the newest ${d.run_sample.toLocaleString()}.`}>
                    newest {d.run_sample.toLocaleString()} runs
                  </span>
                ) : null,
              ]
            : []
        }
        actions={
          <SegmentedControl
            size="sm"
            value={window}
            onValueChange={(w) => setParams((p) => new URLSearchParams({ ...Object.fromEntries(p), window: w }), { replace: true })}
            options={WINDOWS.map((w) => ({ value: w.value, label: w.label }))}
          />
        }
      />
      {fleet.isError ? <ErrorState title="Couldn't load the fleet map" reason={(fleet.error as Error).message} /> : null}
      {fleet.isLoading ? <SkelRows count={6} label="Loading the fleet map" /> : null}
      {d && d.nodes.length === 0 && registered.length === 0 ? (
        <EmptyState title="No calls in this window">Runs that call between agent nodes draw here.</EmptyState>
      ) : null}
      {d && (d.nodes.length > 0 || registered.length > 0) ? (
        <div className="flex h-[calc(100vh-11rem)] min-h-[28rem] flex-col">
          <FleetMap nodes={d.nodes} edges={d.edges} registered={registered} onOpenNode={(id) => navigate(`/agents?node=${encodeURIComponent(id)}&window=${window}`)} />
        </div>
      ) : null}
    </div>
  );
}
