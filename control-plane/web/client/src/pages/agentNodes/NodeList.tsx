import { Link } from "react-router";
import { Brain } from "lucide-react";
import { cn } from "@/lib/utils";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import { Sparkline } from "@/components/kit/Sparkline";
import { identityStyle } from "@/components/kit/identity";
import { formatDuration } from "@/utils/duration";
import { ago } from "@/pages/dashboard/devDashboard";
import type { DevWindow } from "@/services/dashboardService";
import { badRuns, beatAge, errText, rpmText, type ListNode } from "./nodeModel";

/*
 * One dense row per node, failing first: state, rpm, error % with its sparkline, p95, heartbeat age, version,
 * reasoners and last deploy. A row click opens the preview; the name is a real link to the node's page, so
 * Cmd-click opens it in a new tab. With the preview open the last three columns fold away.
 */

const FULL = "grid-cols-[minmax(10rem,1.4fr)_7.5rem_3.5rem_minmax(8rem,1fr)_4rem_3.5rem_4rem_3rem_3.5rem]";
const COMPACT = "grid-cols-[minmax(9rem,1.4fr)_7.5rem_3.5rem_minmax(6rem,1fr)_4rem_3.5rem]";

export function nodeHref(id: string, window?: DevWindow): string {
  const p = new URLSearchParams({ node: id });
  if (window) p.set("window", window);
  return `/agents?${p}`;
}

export function NodeList({
  rows,
  minutes,
  window,
  peek,
  onPeek,
  loadReady,
  now,
}: {
  rows: ListNode[];
  minutes: number;
  window: DevWindow;
  peek: string | null;
  onPeek: (id: string | null) => void;
  /** False until the load arrives: load cells stay empty, never zero. */
  loadReady: boolean;
  now: number;
}) {
  const compact = !!peek;
  const grid = cn("grid items-center gap-x-3", compact ? COMPACT : FULL);
  return (
    <div role="table" aria-label="Agent nodes" aria-rowcount={rows.length} className="flex min-w-0 flex-col">
      <div role="row" className={cn(grid, "h-7 px-2 text-meta text-muted-foreground")}>
        <span role="columnheader">Node</span>
        <span role="columnheader">State</span>
        <span role="columnheader" className="text-right" title="Runs per minute">
          rpm
        </span>
        <span role="columnheader" className="pl-1" title="Failed and timed-out runs">
          Errors
        </span>
        <span role="columnheader" className="text-right">
          p95
        </span>
        <span role="columnheader" className="text-right" title="Last heartbeat">
          Beat
        </span>
        {compact ? null : (
          <>
            <span role="columnheader" className="text-right">
              Version
            </span>
            <span role="columnheader" className="flex justify-end" title="Reasoners and skills">
              <Brain aria-label="Reasoners and skills" className="size-3.5" />
            </span>
            <span role="columnheader" className="text-right" title="Last registration">
              Deploy
            </span>
          </>
        )}
      </div>
      <div role="rowgroup" className="flex flex-col">
        {rows.map((r) => (
          <Row key={r.node.id} r={r} grid={grid} compact={compact} minutes={minutes} window={window} picked={peek === r.node.id} onPeek={onPeek} loadReady={loadReady} now={now} />
        ))}
      </div>
    </div>
  );
}

function Row({
  r,
  grid,
  compact,
  minutes,
  window,
  picked,
  onPeek,
  loadReady,
  now,
}: {
  r: ListNode;
  grid: string;
  compact: boolean;
  minutes: number;
  window: DevWindow;
  picked: boolean;
  onPeek: (id: string | null) => void;
  loadReady: boolean;
  now: number;
}) {
  const { node, health, load } = r;
  const bad = badRuns(load);
  const beat = beatAge(node, now);
  const stale = beat !== null && beat > 60_000;
  const cells = load?.cells ?? [];
  const id = node.id || "unknown";
  return (
    <div
      role="row"
      aria-selected={picked}
      onClick={() => onPeek(picked ? null : node.id)}
      className={cn(grid, "min-h-row-dense cursor-default rounded-md px-2 hover:bg-well", picked && "bg-press hover:bg-press")}
      style={identityStyle(id)}
    >
      <span role="cell" className="flex min-w-0 items-center gap-2">
        <NodeAvatar id={id} size="sm" health={health.key} />
        <Link
          to={nodeHref(node.id, window)}
          onClick={(e) => e.stopPropagation()}
          className="truncate text-body font-medium text-foreground outline-none hover:underline focus-visible:underline"
          translate="no"
        >
          {node.id || "(unknown)"}
        </Link>
      </span>
      <span role="cell" className="min-w-0">
        <StatusChip health={health} quiet={health.key === "ready"} />
      </span>
      <span role="cell" className={cn("af-figure text-right text-body", !load?.runs && "text-muted-foreground")}>
        {loadReady ? rpmText(load?.runs ?? 0, minutes) : ""}
      </span>
      <span role="cell" className="flex min-w-0 items-center gap-2 pl-1">
        <span className={cn("af-figure w-11 shrink-0 text-right text-body", bad ? "text-status-error" : "text-muted-foreground")} title={load ? `${bad.toLocaleString()} of ${load.runs.toLocaleString()} runs` : undefined}>
          {loadReady ? errText(load) || "—" : ""}
        </span>
        {cells.length && load?.runs ? (
          <Sparkline
            data={cells.map((c) => c.runs)}
            failed={cells.map((c) => c.failed)}
            stretch
            height={16}
            className="min-w-0 flex-1"
            label={`${id}: ${load.runs.toLocaleString()} runs, ${bad.toLocaleString()} failed`}
          />
        ) : null}
      </span>
      <span role="cell" className="af-figure text-right text-body">
        {load?.p95_ms ? formatDuration(load.p95_ms) : ""}
      </span>
      <span
        role="cell"
        className={cn("af-figure text-right text-meta", stale ? "text-status-warning" : "text-muted-foreground")}
        title={node.last_heartbeat ? new Date(node.last_heartbeat).toUTCString() : "No heartbeat"}
      >
        {beat === null ? "—" : beat < 60_000 ? `${Math.max(1, Math.round(beat / 1000))}s` : ago(beat / 1000)}
      </span>
      {compact ? null : (
        <>
          <span role="cell" className="af-figure truncate text-right text-meta text-muted-foreground">
            {node.version ? `v${node.version.replace(/^v/, "")}` : "—"}
          </span>
          <span role="cell" className="af-figure text-right text-meta text-muted-foreground">
            {node.reasoner_count + node.skill_count}
          </span>
          <span role="cell" className="af-figure text-right text-meta text-muted-foreground" title={r.registeredAt ? new Date(r.registeredAt).toUTCString() : undefined}>
            {r.registeredAt ? ago((now - Date.parse(r.registeredAt)) / 1000) : "—"}
          </span>
        </>
      )}
    </div>
  );
}
