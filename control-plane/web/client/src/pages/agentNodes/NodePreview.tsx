import { Link, useNavigate } from "react-router";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Activity, ArrowUpRight, CircleAlert, Gauge, HeartPulse, X } from "lucide-react";
import { StatTile, StatTiles } from "@/components/kit/StatTile";
import { cn } from "@/lib/utils";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import { Sparkline } from "@/components/kit/Sparkline";
import { identityStyle } from "@/components/kit/identity";
import { SkelRows } from "@/components/kit/Kit";
import { formatDuration } from "@/utils/duration";
import { getDeveloperDashboard, getFailureGroups, type DevWindow } from "@/services/dashboardService";
import { getNodeLogLines } from "@/services/nodeProfileApi";
import { ago, bucketLabel, failRate, utcMoment } from "@/pages/dashboard/devDashboard";
import { badRuns, beatAge, errText, levelQuery, rpmText, type ListNode } from "./nodeModel";
import { nodeHref } from "./NodeList";
import { CopyChip } from "./CopyChip";

/*
 * A node at a glance beside the list: state, four figures, its traffic, its worst reasoners, its top error groups
 * and its newest error lines. "Open" (or the name) goes to the full page; Cmd-click opens a new tab.
 */

export function NodePreview({ r, window, minutes, now, onClose }: { r: ListNode; window: DevWindow; minutes: number; now: number; onClose: () => void }) {
  const navigate = useNavigate();
  const id = r.node.id;
  const d = useQuery({
    queryKey: ["node-preview-dash", id, window],
    queryFn: () => getDeveloperDashboard({ window, agents: [id] }),
    placeholderData: keepPreviousData,
    staleTime: 30_000,
  });
  const errs = useQuery({
    queryKey: ["node-preview-errors", id, d.data?.from, d.data?.to],
    queryFn: ({ signal }) => getFailureGroups({ from: d.data!.from, to: d.data!.to, agents: [id] }, signal),
    enabled: !!d.data,
    staleTime: 30_000,
  });
  const lines = useQuery({
    queryKey: ["node-preview-lines", id, d.data?.from, d.data?.to],
    queryFn: ({ signal }) => getNodeLogLines(id, { from: d.data!.from, to: d.data!.to, levels: levelQuery("error"), limit: 4 }, signal),
    enabled: !!d.data,
    staleTime: 30_000,
    retry: false,
  });
  const load = r.load;
  const beat = beatAge(r.node, now);
  const href = nodeHref(id, window);
  const reasoners = d.data?.reasoners ?? [];

  return (
    <aside aria-label={`Agent node ${id}`} className="flex h-full min-w-0 flex-col gap-4 overflow-y-auto overscroll-contain px-4 py-3" style={identityStyle(id)}>
      <header className="flex min-w-0 items-center gap-2">
        <NodeAvatar id={id} size="md" health={r.health.key} />
        <Link to={href} className="truncate text-heading font-semibold text-foreground hover:underline" translate="no">
          {id}
        </Link>
        <CopyChip bare label="node id" value={id} />
        <span className="flex-1" />
        <Link
          to={href}
          className="af-btn"
          data-size="sm"
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
            e.preventDefault();
            navigate(href);
          }}
        >
          <ArrowUpRight aria-hidden />
          Open
        </Link>
        <button type="button" className="af-btn" data-size="sm" aria-label="Close preview" onClick={onClose}>
          <X aria-hidden />
        </button>
      </header>

      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-meta text-muted-foreground">
        <StatusChip health={r.health} />
        {r.node.version ? <span className="af-figure">v{r.node.version.replace(/^v/, "")}</span> : null}
        <span>{r.node.deployment_type === "serverless" ? "Serverless" : "Long-running"}</span>
        {r.registeredAt ? <span title={utcMoment(r.registeredAt)}>deployed {ago((now - Date.parse(r.registeredAt)) / 1000)} ago</span> : null}
      </div>

      <StatTiles size="sm">
        <StatTile icon={Activity} label="rpm" value={rpmText(load?.runs ?? 0, minutes)} />
        <StatTile icon={CircleAlert} tone="error" label="Errors" value={errText(load) || "0%"} alert={badRuns(load) > 0} />
        <StatTile icon={Gauge} label="p95" value={load?.p95_ms ? formatDuration(load.p95_ms) : "—"} />
        <StatTile icon={HeartPulse} label="Beat" value={beat === null ? "—" : beat < 60_000 ? `${Math.max(1, Math.round(beat / 1000))}s` : ago(beat / 1000)} alert={beat !== null && beat > 60_000} />
      </StatTiles>

      {load?.cells.length && load.runs ? (
        <div className="flex h-9 shrink-0 items-end">
        <Sparkline
          data={load.cells.map((c) => c.runs)}
          failed={load.cells.map((c) => c.failed)}
          stretch
          height={36}
          tone="identity"
          label={`${load.runs.toLocaleString()} runs, ${badRuns(load).toLocaleString()} failed`}
          className="w-full"
        />
        </div>
      ) : (
        <p className="m-0 text-meta text-muted-foreground">No runs in window</p>
      )}

      <section aria-label="Reasoners" className="flex flex-col gap-1">
        <h3 className="af-label m-0">Reasoners</h3>
        {d.isLoading ? (
          <SkelRows count={3} label="Loading reasoners" />
        ) : reasoners.length === 0 ? (
          <p className="m-0 text-meta text-muted-foreground">No runs in window</p>
        ) : (
          <ul className="m-0 flex list-none flex-col p-0">
            {reasoners.slice(0, 5).map((x) => {
              const bad = x.failed + x.timed_out;
              return (
                <li key={x.reasoner} className="grid grid-cols-[minmax(0,1fr)_3rem_3.5rem_3.5rem] items-center gap-x-2 py-0.5 text-meta">
                  <span className="truncate text-foreground" translate="no">
                    {x.reasoner}
                  </span>
                  <span className="af-figure text-right">{rpmText(x.runs, minutes)}</span>
                  <span className={cn("af-figure text-right", bad ? "text-status-error" : "text-muted-foreground")}>{failRate(bad, x.runs)}</span>
                  <span className="af-figure text-right text-muted-foreground">{formatDuration(x.p95_ms)}</span>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section aria-label="Errors" className="flex flex-col gap-1">
        <h3 className="af-label m-0">Errors</h3>
        {errs.isLoading || d.isLoading ? (
          <SkelRows count={2} label="Loading errors" />
        ) : (errs.data?.groups ?? []).length === 0 ? (
          <p className="m-0 flex items-center gap-2">
            <StatusChip status="succeeded" label="None" />
          </p>
        ) : (
          <ul className="m-0 flex list-none flex-col p-0">
            {errs.data!.groups.slice(0, 3).map((g) => (
              <li key={g.id} className="flex min-w-0 items-baseline gap-2 py-0.5" title={g.example || g.cause}>
                <code className="min-w-0 flex-1 truncate font-mono text-meta text-foreground">{g.cause}</code>
                <span className="af-figure text-meta text-status-error">{g.count.toLocaleString()}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section aria-label="Newest error lines" className="flex flex-col gap-1">
        <h3 className="af-label m-0">Error logs</h3>
        {lines.isError ? (
          <p className="m-0 text-meta text-muted-foreground" title={(lines.error as Error).message}>
            Logs unavailable
          </p>
        ) : (lines.data?.lines ?? []).length === 0 ? (
          <p className="m-0 text-meta text-muted-foreground">{lines.isLoading ? "" : "None in window"}</p>
        ) : (
          <ul className="m-0 flex list-none flex-col p-0 font-mono text-meta">
            {lines.data!.lines.map((l) => (
              <li key={l.event_id} className="flex min-w-0 gap-2 py-0.5">
                <span className="shrink-0 text-muted-foreground">{bucketLabel(l.at, 7_200)}</span>
                {l.run_id ? (
                  <Link to={`/runs/${encodeURIComponent(l.run_id)}`} className="min-w-0 flex-1 truncate text-foreground hover:underline" title={l.message}>
                    {l.message}
                  </Link>
                ) : (
                  <span className="min-w-0 flex-1 truncate text-foreground" title={l.message}>
                    {l.message}
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>
    </aside>
  );
}
