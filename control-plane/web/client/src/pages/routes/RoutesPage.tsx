import { Link, useNavigate } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { Plus, Split, TriangleAlert } from "lucide-react";
import { EmptyState, ErrorState, PageHeader, SkelRows } from "@/components/kit/Kit";
import { ArmChip, SplitBar } from "@/components/kit/ArmCompare";
import { formatDuration } from "@/utils/duration";
import { ago } from "@/pages/dashboard/devDashboard";
import { listRoutes } from "@/services/trafficApi";
import { RouteStatusChip, stickyLabel } from "./routeModel";

/*
 * Routes: callable names the control plane owns, each split across 2-3 reasoners. One dense row per route: status,
 * name, the split, its arms, and 24 h of runs, errors and p95. A row opens the route.
 */

export function RoutesPage() {
  const navigate = useNavigate();
  const q = useQuery({ queryKey: ["routes"], queryFn: ({ signal }) => listRoutes(signal), refetchInterval: 15_000 });
  const routes = q.data?.routes ?? [];
  const now = Date.now();
  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-5">
      <PageHeader
        title="Routes"
        meta={[routes.length ? `${routes.length} routes` : null, `${routes.filter((r) => r.status === "live").length} live`]}
        actions={
          <button type="button" className="af-btn" data-variant="primary" onClick={() => navigate("/routes/new")}>
            <Plus aria-hidden />
            New route
          </button>
        }
      />
      {q.error ? (
        <ErrorState title="Couldn't load routes" reason={(q.error as Error).message} onRetry={() => q.refetch()} />
      ) : q.isLoading ? (
        <SkelRows label="Loading routes" />
      ) : !routes.length ? (
        <EmptyState
          title="No routes yet"
          action={
            <Link to="/routes/new" className="af-btn" data-variant="primary">
              <Split aria-hidden />
              New route
            </Link>
          }
        >
          One name, split across reasoners.
        </EmptyState>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[880px] border-collapse">
            <thead>
              <tr className="text-left text-meta text-muted-foreground">
                <th className="px-2 py-1 font-normal">Route</th>
                <th className="w-56 px-2 py-1 font-normal">Split</th>
                <th className="px-2 py-1 font-normal">Arms</th>
                <th className="px-2 py-1 text-right font-normal">Runs 24 h</th>
                <th className="px-2 py-1 text-right font-normal">Errors</th>
                <th className="px-2 py-1 text-right font-normal">p95</th>
                <th className="px-2 py-1 text-right font-normal">Last call</th>
              </tr>
            </thead>
            <tbody>
              {routes.map((r) => {
                const bad = r.arms.some((a) => a.state !== "ok") || !r.check.compatible;
                return (
                  <tr
                    key={r.name}
                    className="cursor-pointer border-t border-rule hover:bg-field/60"
                    onClick={() => navigate(`/routes/${encodeURIComponent(r.name)}`)}
                  >
                    <td className="px-2 py-2">
                      <span className="flex min-w-0 flex-col gap-1">
                        <Link
                          to={`/routes/${encodeURIComponent(r.name)}`}
                          className="truncate font-mono text-body font-medium text-foreground"
                          onClick={(e) => e.stopPropagation()}
                        >
                          {r.name}
                        </Link>
                        <span className="flex items-center gap-1.5">
                          <RouteStatusChip status={r.status} />
                          <span className="text-meta text-muted-foreground">{stickyLabel(r.stickiness)}</span>
                          {r.conflict ? (
                            <span className="af-status-chip" data-tone={r.conflict.shadowed ? "error" : "warning"} title={r.conflict.message}>
                              <TriangleAlert aria-hidden />
                              {r.conflict.shadowed ? `node ${r.conflict.node} wins` : `name clashes with node ${r.conflict.node}`}
                            </span>
                          ) : null}
                          {bad ? (
                            <span className="af-status-chip" data-tone="error" title="An arm is missing, offline or its inputs differ">
                              <TriangleAlert aria-hidden />
                              check arms
                            </span>
                          ) : null}
                        </span>
                      </span>
                    </td>
                    <td className="px-2 py-2">
                      <SplitBar shares={r.arms.map((a) => a.share)} labels={r.arms.map((a) => a.label)} className="h-5" />
                    </td>
                    <td className="px-2 py-2">
                      <span className="flex flex-col gap-0.5">
                        {r.arms.map((a, i) => (
                          <ArmChip key={a.id} index={i} name={a.label} />
                        ))}
                      </span>
                    </td>
                    <td className="af-figure px-2 py-2 text-right text-body">{r.summary?.runs.toLocaleString() ?? "—"}</td>
                    <td className="af-figure px-2 py-2 text-right text-body">{r.summary?.runs ? `${r.summary.error_pct.toFixed(1)}%` : "—"}</td>
                    <td className="af-figure px-2 py-2 text-right text-body">{formatDuration(r.summary?.p95_ms ?? null)}</td>
                    <td className="af-figure px-2 py-2 text-right text-meta text-muted-foreground">
                      {r.summary?.last_at ? `${ago((now - Date.parse(r.summary.last_at)) / 1000)} ago` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
