import { Link } from "react-router";
import { cn } from "@/lib/utils";
import { Section } from "@/components/kit/Kit";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import type { AgentNodeSummary } from "@/types/agentfield";
import { HEALTH_ORDER, heartbeatAgeMs, type NodeHealth } from "@/utils/nodeHealth";
import { ago } from "./devDashboard";

/*
 * Agent nodes as infrastructure: state, heartbeat age, version, last registration and runs in the window, one dense
 * row each, what needs someone first. Readiness is the shared node-health model, the same one the header counts.
 */

export type GridNode = { node: AgentNodeSummary; health: NodeHealth; runs: number; registeredAt?: string; slots?: { running: number; max: number } };

const GRID = "grid grid-cols-[minmax(0,1fr)_auto_3.5rem_3.5rem_3.5rem_3.5rem] items-center gap-x-3";

function Head() {
  return (
    <div className={cn(GRID, "px-2 text-meta text-muted-foreground")} aria-hidden>
      <span>Node</span>
      <span>State</span>
      <span className="text-right">Beat</span>
      <span className="text-right">Version</span>
      <span className="text-right">Deploy</span>
      <span className="text-right">Runs</span>
    </div>
  );
}

function NodeRow({ r, now }: { r: GridNode; now: number }) {
  const beat = heartbeatAgeMs(r.node, now);
  const stale = beat !== null && beat > 60_000;
  return (
    <li>
      <Link to={`/agents?node=${encodeURIComponent(r.node.id)}`} className={cn(GRID, "rounded-md px-2 py-1 hover:bg-well")}>
        <span className="flex min-w-0 items-center gap-2" translate="no">
          <NodeAvatar id={r.node.id} size="xs" health={r.health.key} />
          <span className="truncate text-body">{r.node.id}</span>
        </span>
        <StatusChip health={r.health} quiet={r.health.key === "ready"} />
        <span className={cn("af-figure text-right text-meta", stale ? "text-status-warning" : "text-muted-foreground")}>{beat === null ? "—" : `${ago(beat / 1000)}`}</span>
        <span className="af-figure truncate text-right text-meta text-muted-foreground">{r.node.version ? `v${r.node.version.replace(/^v/, "")}` : "—"}</span>
        <span className="af-figure text-right text-meta text-muted-foreground" title={r.registeredAt ? new Date(r.registeredAt).toUTCString() : undefined}>
          {r.registeredAt ? ago((now - Date.parse(r.registeredAt)) / 1000) : "—"}
        </span>
        <span className="af-figure text-right text-meta">{r.slots ? `${r.slots.running}/${r.slots.max}` : r.runs ? r.runs.toLocaleString() : <span className="text-muted-foreground">0</span>}</span>
      </Link>
    </li>
  );
}

export function NodeGrid({ rows }: { rows: GridNode[] }) {
  if (rows.length === 0) return null;
  const now = Date.now();
  const sorted = [...rows].sort(
    (a, b) => HEALTH_ORDER.indexOf(a.health.key) - HEALTH_ORDER.indexOf(b.health.key) || b.runs - a.runs || a.node.id.localeCompare(b.node.id),
  );
  const ready = rows.filter((r) => r.health.key === "ready").length;
  const half = Math.ceil(sorted.length / 2);
  const cols = sorted.length > 6 ? [sorted.slice(0, half), sorted.slice(half)] : [sorted];
  return (
    <Section title="Agent nodes" count={`${ready} of ${rows.length} ready`} to="/agents" toLabel="Agent nodes">
      <div className={cn("grid gap-x-8 gap-y-1", cols.length > 1 && "lg:grid-cols-2")}>
        {cols.map((col, i) => (
          <div key={i} className="flex min-w-0 flex-col">
            <Head />
            <ul className="m-0 flex list-none flex-col p-0">
              {col.map((r) => (
                <NodeRow key={r.node.id} r={r} now={now} />
              ))}
            </ul>
          </div>
        ))}
      </div>
    </Section>
  );
}
