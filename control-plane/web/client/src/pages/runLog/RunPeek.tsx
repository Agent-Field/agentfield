import { useMemo } from "react";
import { Link, useNavigate } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { ArrowUpRight, Link2, RotateCcw, X } from "lucide-react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { DataFields } from "@/components/kit/DataFields";
import { useErrorNotification } from "@/components/ui/notification";
import type { FailureGroup } from "@/services/runLogApi";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { Skeleton } from "@/components/ui/skeleton";
import { StatusIcon } from "@/components/ui/status-pill";
import { UnifiedJsonViewer } from "@/components/ui/UnifiedJsonViewer";
import { useRestartExecution, useRunDAG, useStepDetail } from "@/hooks/queries";
import { getExecutionLogs } from "@/services/executionsApi";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import { blockedRunTitle, getStatusLabel, isSucceededWithBlocks, normalizeExecutionStatus, runDisplayStatus } from "@/utils/status";
import { formatAbsoluteStarted, hasMeaningfulPayload } from "@/pages/runsPageUtils";
import type { RunLogRow } from "@/services/runLogApi";
import { STATUS_GROUPS } from "./RunTimeline";
import { restartTargetId } from "./restartTarget";
import { formatDuration } from "@/utils/duration";

const nf = new Intl.NumberFormat();
const WATERFALL_MAX = 40;


function fillFor(status: string): string {
  const s = normalizeExecutionStatus(status);
  return (STATUS_GROUPS.find((g) => (g.statuses as readonly string[]).includes(s)) ?? STATUS_GROUPS.find((g) => g.key === "cancelled")!).fill;
}

interface RunPeekProps {
  row: RunLogRow;
  onClose: () => void;
  onCopyLink: () => void;
  /** Opens the full run page, keeping the list for Back. */
  onOpenFull: () => void;
  href: string;
  /** The selected failure group, when this run belongs to it. */
  cause?: FailureGroup;
  onShowCause?: (id: string) => void;
}

export function RunPeek({ row, onClose, onCopyLink, onOpenFull, href, cause: group }: RunPeekProps) {
  const navigate = useNavigate();
  const showError = useErrorNotification();
  const restart = useRestartExecution();
  const status = normalizeExecutionStatus(row.status);
  const shown = runDisplayStatus(row);
  const blocks = isSucceededWithBlocks(shown) ? blockedRunTitle(row.blocked_calls ?? 0) : undefined;
  const dag = useRunDAG(row.run_id);
  const root = useStepDetail(row.root_execution_id);
  const logs = useQuery({
    queryKey: ["run-peek-logs", row.root_execution_id],
    queryFn: () => getExecutionLogs(row.root_execution_id, { tail: 50 }),
    staleTime: 30_000,
  });
  const failed = status === "failed" || status === "timeout";
  const cause = row.error || row.status_reason;
  const trigger = dag.data?.trigger;

  const waterfall = useMemo(() => {
    const nodes = dag.data?.timeline ?? [];
    if (!nodes.length) return null;
    const starts = nodes.map((n) => new Date(n.started_at).getTime());
    const t0 = Math.min(...starts);
    const ends = nodes.map((n, i) => (n.completed_at ? new Date(n.completed_at).getTime() : starts[i] + (n.duration_ms ?? 0)));
    const t1 = Math.max(t0 + 1, ...ends);
    const span = t1 - t0;
    const sorted = nodes
      .map((n, i) => ({ n, s: starts[i], e: Math.max(ends[i], starts[i]) }))
      .sort((a, b) => a.s - b.s || a.n.workflow_depth - b.n.workflow_depth);
    return {
      rows: sorted.slice(0, WATERFALL_MAX).map(({ n, s, e }) => ({
        id: n.execution_id,
        label: n.reasoner_id || n.agent_node_id,
        depth: n.workflow_depth,
        status: n.status,
        left: ((s - t0) / span) * 100,
        width: Math.max(0.5, ((e - s) / span) * 100),
        duration: n.duration_ms ?? (n.completed_at ? e - s : undefined),
      })),
      total: nodes.length,
      span,
    };
  }, [dag.data]);

  return (
    <aside aria-label={`Run ${row.run_id}`} className="flex h-full min-w-0 flex-col">
      <header className="space-y-3 px-4 pb-3 pt-3">
        <div className="flex items-center gap-2">
          <Button asChild size="sm" className="h-8 gap-1.5">
            <Link
              to={href}
              onClick={(e) => {
                if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
                e.preventDefault();
                onOpenFull();
              }}
            >
              Open run
              <ArrowUpRight className="size-3.5" aria-hidden />
            </Link>
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="h-8 gap-1.5"
            aria-disabled={restart.isPending || undefined}
            onClick={() => {
              if (restart.isPending) return;
              restart.mutate(restartTargetId(dag.data?.timeline, row.root_execution_id), {
                onSuccess: (r) => navigate(`/runs/${encodeURIComponent(r.run_id)}`),
                onError: (err) => showError(`Couldn't restart: ${err.message}`),
              });
            }}
          >
            <RotateCcw className="size-3.5" aria-hidden />
            {restart.isPending ? "Restarting…" : "Restart run"}
          </Button>
          <Button variant="ghost" size="sm" className="h-8 gap-1.5" onClick={onCopyLink}>
            <Link2 className="size-3.5" aria-hidden />
            Copy link
          </Button>
          <span className="flex-1" />
          <Button variant="ghost" size="icon" className="size-9 shrink-0" aria-label="Close preview" onClick={onClose}>
            <X className="size-4" aria-hidden />
          </Button>
        </div>
        <div className="min-w-0">
          <h2 className="flex min-w-0 items-center gap-2 text-base font-semibold" translate="no">
            <StatusIcon status={shown} />
            <span className="truncate" title={row.reasoner}>
              {row.reasoner}
            </span>
            <span className="truncate text-body font-normal text-muted-foreground">{row.agent}</span>
          </h2>
          <p className="mt-1 flex flex-wrap items-center gap-x-2 text-meta tabular-nums text-muted-foreground">
            <span className={blocks ? statusTone.warning.fg : undefined} title={blocks}>
              {getStatusLabel(shown)}
            </span>
            {row.duration_ms != null ? <span>· {formatDuration(row.duration_ms)}</span> : null}
            <span>· {nf.format(row.steps)} {row.steps === 1 ? "step" : "steps"}</span>
            <span>· {formatAbsoluteStarted(row.started_at)}</span>
          </p>
          <p className="mt-1 flex min-w-0 items-center gap-1">
            <span className="truncate font-mono text-meta text-muted-foreground" translate="no">
              {row.run_id}
            </span>
            <CopyButton value={row.run_id} tooltip="Copy run ID" className="size-7 shrink-0" />
          </p>
        </div>
        {failed && cause ? (
          <div className={cn("space-y-1.5 rounded-md px-3 py-2", statusTone.error.bg)}>
            <p className={cn("whitespace-pre-wrap break-words font-mono text-meta", statusTone.error.fg)}>{cause}</p>
            {group ? (
              <p className="text-meta tabular-nums text-muted-foreground">
                Same cause: <span className="font-medium text-foreground">{nf.format(group.count)} runs</span> · {nf.format(group.agents.length)}{" "}
                {group.agents.length === 1 ? "node" : "nodes"}
              </p>
            ) : null}
          </div>
        ) : null}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-meta">
          {(row.nodes?.length ? row.nodes : [row.agent]).map((n) => (
            <span key={n} className="inline-flex items-center gap-1" translate="no">
              <NodeAvatar id={n} size="xs" />
              {n}
            </span>
          ))}
          {trigger ? (
            <span className="text-muted-foreground">
              · {trigger.source_name} {trigger.event_type}
            </span>
          ) : null}
        </div>
      </header>

      <div className="min-h-0 flex-1 space-y-6 overflow-y-auto overscroll-contain px-4 py-4">
        <section aria-labelledby="peek-timeline">
          <h3 id="peek-timeline" className="mb-2 flex items-baseline justify-between text-meta font-medium text-muted-foreground">
            Calls
            {waterfall ? (
              <span className="tabular-nums">
                {/* Step timestamps are whole seconds; the run's own duration is exact, so it wins when they agree to the second. */}
                {formatDuration(
                  row.duration_ms != null && Math.abs(waterfall.span - row.duration_ms) < 1000 ? row.duration_ms : waterfall.span,
                )}
              </span>
            ) : null}
          </h3>
          {dag.isLoading ? (
            <div className="space-y-1.5" aria-hidden>
              {Array.from({ length: 4 }, (_, i) => (
                <Skeleton key={i} className="h-5 w-full" />
              ))}
            </div>
          ) : dag.isError ? (
            <p className="text-meta text-muted-foreground">Couldn't load calls.</p>
          ) : waterfall ? (
            <>
              <ol className="space-y-px">
                {waterfall.rows.map((s) => (
                  <li key={s.id} className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)_3.5rem] items-center gap-2 text-meta">
                    <span className="truncate" style={{ paddingInlineStart: Math.min(s.depth, 6) * 8 }} title={s.label}>
                      {s.label}
                    </span>
                    <span className="relative h-3 rounded-sm bg-muted/60" aria-hidden>
                      <span
                        className="absolute inset-y-0 rounded-sm"
                        style={{ left: `${s.left}%`, width: `${s.width}%`, background: fillFor(s.status) }}
                      />
                    </span>
                    <span className="text-right tabular-nums text-muted-foreground">
                      {s.duration != null ? formatDuration(s.duration) : getStatusLabel(s.status)}
                    </span>
                  </li>
                ))}
              </ol>
              {waterfall.total > WATERFALL_MAX ? (
                <p className="mt-2 text-meta text-muted-foreground">
                  First {WATERFALL_MAX} of {nf.format(waterfall.total)}.{" "}
                  <Link className="underline underline-offset-2" to={href}>
                    Open run
                  </Link>
                </p>
              ) : null}
            </>
          ) : null}
        </section>

        <section aria-labelledby="peek-io" className="space-y-3">
          <h3 id="peek-io" className="text-meta font-medium text-muted-foreground">
            Input
          </h3>
          {root.isLoading ? (
            <Skeleton className="h-24 w-full" />
          ) : root.isError ? (
            <p className="text-meta text-muted-foreground">Couldn't load input.</p>
          ) : (
            <>
              {hasMeaningfulPayload(root.data?.input_data) ? <DataFields data={root.data?.input_data} /> : null}
              {hasMeaningfulPayload(root.data?.output_data) ? (
                <UnifiedJsonViewer data={root.data?.output_data} title="Output" collapsible showCopyButton maxHeight="16rem" />
              ) : null}
              {!hasMeaningfulPayload(root.data?.input_data) && !hasMeaningfulPayload(root.data?.output_data) ? (
                <p className="text-meta text-muted-foreground">No input or output</p>
              ) : null}
            </>
          )}
        </section>

        {logs.data?.entries?.length ? (
          <section aria-labelledby="peek-logs">
            <h3 id="peek-logs" className="mb-2 text-meta font-medium text-muted-foreground">
              Logs
            </h3>
            <ol className="space-y-0.5 font-mono text-meta">
              {logs.data.entries.map((l) => (
                <li key={l.event_id} className="grid grid-cols-[4.5rem_minmax(0,1fr)] gap-2">
                  <time className="tabular-nums text-muted-foreground" dateTime={l.ts}>
                    {new Date(l.ts).toLocaleTimeString(undefined, { hour12: false })}
                  </time>
                  <span className={cn("break-words", l.level === "error" && statusTone.error.fg)}>{l.message}</span>
                </li>
              ))}
            </ol>
          </section>
        ) : null}
      </div>
    </aside>
  );
}
