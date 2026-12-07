import { Link } from "react-router";
import { cn } from "@/lib/utils";
import { ErrorState, Section, SkelRows } from "./Kit";
import { Sparkline } from "./Sparkline";
import { StatusChip } from "./StatusChip";
import type { DevWindow, FailureGroups } from "@/services/dashboardService";
import { FAILING, groupTrend, runsLink } from "./failureGroups";
import { utcDay } from "./timeLabels";
import { causeLogsHref } from "@/pages/fleetLogs/logsQuery";

/*
 * Errors as groups: the masked fingerprint, a count sparkline over the window, runs, first and last seen, and the
 * reasoners it hit. The newest real message is the hover. A row opens Runs filtered to that cause.
 */

const SHOWN = 6;
export const ERROR_BARS = 30;
const GRID = "grid grid-cols-[minmax(0,1fr)_8rem_3.5rem_8rem] items-center gap-x-4";

function seen(first: string, last: string): string {
  const a = utcDay(first);
  const b = utcDay(last);
  return a === b ? a : `${a} – ${b}`;
}

export function ErrorGroups({ window, agents, groups, loading, error }: { window: DevWindow; agents: string[]; groups?: FailureGroups; loading: boolean; error: Error | null }) {
  const now = Date.now();
  const list = groups?.groups ?? [];
  const agentParam = agents.length ? agents.join(",") : undefined;
  return (
    <Section title="Errors" count={groups ? `${list.length} groups · ${groups.total.toLocaleString()} runs` : undefined} to={runsLink(window, { status: FAILING.join(","), agent: agentParam })} toLabel="Runs">
      {loading ? (
        <SkelRows count={4} label="Loading errors" />
      ) : error ? (
        <ErrorState title="Couldn't load errors" reason={error.message} />
      ) : list.length === 0 ? (
        <p className="m-0 flex min-h-row items-center gap-2 px-2 text-body text-muted-foreground">
          <StatusChip status="succeeded" label="None" />
        </p>
      ) : (
        <ul className="m-0 flex list-none flex-col p-0">
          {list.slice(0, SHOWN).map((g) => {
            const trend = groupTrend(g, now);
            return (
              <li key={g.id} className="flex min-w-0 items-center gap-1">
                <Link to={runsLink(window, { status: FAILING.join(","), cause: g.id, agent: agentParam })} className={cn(GRID, "min-w-0 flex-1 rounded-md px-2 py-1 hover:bg-well")} title={g.example || g.cause}>
                  <span className="flex min-w-0 flex-col">
                    <span className="flex min-w-0 items-center gap-1.5">
                      {trend ? <StatusChip tone="error" status="failed" label={trend === "new" ? "New" : "Rising"} /> : null}
                      <code className="truncate font-mono text-meta text-foreground">{g.cause}</code>
                    </span>
                    <span className="truncate text-meta text-muted-foreground" translate="no">
                      {g.reasoners
                        .slice(0, 3)
                        .map((r) => r.value)
                        .join(" · ")}
                      {g.reasoners.length > 3 ? ` +${g.reasoners.length - 3}` : ""}
                    </span>
                  </span>
                  {g.spark ? (
                    <Sparkline data={g.spark} failed={g.spark} stretch height={16} label={`${g.count.toLocaleString()} failures over the window`} />
                  ) : (
                    <span />
                  )}
                  <span className="af-figure text-right text-body text-status-error">{g.count.toLocaleString()}</span>
                  <span className="af-figure truncate text-right text-meta text-muted-foreground">{seen(g.first_seen, g.last_seen)}</span>
                </Link>
                <Link to={causeLogsHref(g.cause, g.first_seen, g.last_seen)} className="af-btn shrink-0" data-size="sm" data-variant="quiet" title="Lines behind this error">
                  Logs
                </Link>
              </li>
            );
          })}
        </ul>
      )}
      {list.length > SHOWN ? <p className="af-meta px-2">+{list.length - SHOWN} groups</p> : null}
    </Section>
  );
}
