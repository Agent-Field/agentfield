import { useState } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import { Hint, Section } from "@/components/kit/Kit";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Sparkline } from "@/components/kit/Sparkline";
import { formatDuration } from "@/utils/duration";
import type { DevDashboard, DevDashboardReasoner } from "@/services/dashboardService";
import { ago, failRate } from "./devDashboard";

/*
 * Reasoners as endpoints: one dense row each, ranked by impact (failed runs, then volume). A row picks the reasoner
 * the charts above show; picking it again goes back to every reasoner.
 */

const FIRST = 12;
const SPARK = 30;
const GRID = "grid grid-cols-[minmax(11rem,1.6fr)_4rem_minmax(7rem,1fr)_3.75rem_3.75rem_3.75rem_minmax(5rem,0.8fr)_4.5rem] items-center gap-x-3";

/** Fold cells into at most `max` slices: counts add, latency keeps the slice's worst p95. */
export function foldCells(cells: DevDashboardReasoner["cells"], max = SPARK) {
  const k = Math.max(1, Math.ceil(cells.length / max));
  const out: { runs: number; failed: number; p95: number }[] = [];
  for (let i = 0; i < cells.length; i += k) {
    const part = cells.slice(i, i + k);
    out.push({
      runs: part.reduce((t, c) => t + c.runs, 0),
      failed: part.reduce((t, c) => t + c.failed, 0),
      p95: Math.max(0, ...part.map((c) => c.p95_ms ?? 0)),
    });
  }
  return out;
}

export function impact(r: DevDashboardReasoner): number {
  return r.failed + r.timed_out;
}

function Row({ r, minutes, deployedAt, picked, onPick }: { r: DevDashboardReasoner; minutes: number; deployedAt?: string; picked: boolean; onPick: () => void }) {
  const cells = foldCells(r.cells);
  const bad = impact(r);
  const rpm = r.runs / minutes;
  return (
    <li>
      <button
        type="button"
        onClick={onPick}
        aria-pressed={picked}
        className={cn(GRID, "w-full rounded-md px-2 py-1 text-left hover:bg-well", picked && "bg-press hover:bg-press")}
      >
        <span className="flex min-w-0 items-center gap-2">
          <NodeAvatar id={r.agent} size="sm" title={r.agent} />
          <span className="flex min-w-0 flex-col">
            <span className="truncate text-body font-medium text-foreground" translate="no">
              {r.reasoner}
            </span>
            <span className="truncate text-meta text-muted-foreground" translate="no">
              {r.agent}
              {r.version ? ` · v${r.version.replace(/^v/, "")}` : ""}
            </span>
          </span>
        </span>
        <span className="af-figure text-right text-body">{rpm >= 10 ? Math.round(rpm).toLocaleString() : rpm >= 1 ? rpm.toFixed(1) : rpm >= 0.005 || !r.runs ? rpm.toFixed(2) : "<0.01"}</span>
        <span className="flex min-w-0 items-center gap-2">
          <span className={cn("af-figure w-12 shrink-0 text-right text-body", bad ? "text-status-error" : "text-muted-foreground")} title={`${bad.toLocaleString()} of ${r.runs.toLocaleString()} runs`}>
            {failRate(bad, r.runs)}
          </span>
          <Sparkline
            data={cells.map((c) => c.runs)}
            failed={cells.map((c) => c.failed)}
            stretch
            height={18}
            className="min-w-0 flex-1"
            label={`${r.reasoner}: ${r.runs.toLocaleString()} runs, ${bad.toLocaleString()} failed`}
          />
        </span>
        <span className="af-figure text-right text-body text-muted-foreground">{formatDuration(r.p50_ms)}</span>
        <span className="af-figure text-right text-body">{formatDuration(r.p95_ms)}</span>
        <span className="af-figure text-right text-body text-muted-foreground">{formatDuration(r.p99_ms)}</span>
        <Sparkline
          data={cells.map((c) => c.p95)}
          stretch
          height={18}
          className="min-w-0"
          label={`${r.reasoner}: p95 per slice, worst ${formatDuration(Math.max(0, ...cells.map((c) => c.p95)))}`}
        />
        <span className="af-figure text-right text-meta text-muted-foreground" title={deployedAt ? `Registered ${new Date(deployedAt).toUTCString()}` : undefined}>
          {deployedAt ? `${ago((Date.now() - Date.parse(deployedAt)) / 1000)} ago` : "—"}
        </span>
      </button>
    </li>
  );
}

export function EndpointTable({ d, focus, onFocus }: { d: DevDashboard; focus?: string; onFocus: (v: string | undefined) => void }) {
  const [all, setAll] = useState(false);
  const minutes = (Date.parse(d.to) - Date.parse(d.from)) / 60_000;
  const deployed = new Map(d.nodes.map((n) => [n.id, n.registered_at]));
  const rows = [...d.reasoners].sort((a, b) => impact(b) - impact(a) || b.runs - a.runs);
  const shown = all ? rows : rows.slice(0, FIRST);
  return (
    <Section
      title="Reasoners"
      count={rows.length.toLocaleString()}
      actions={
        focus ? (
          <button type="button" className="af-btn" data-size="sm" onClick={() => onFocus(undefined)}>
            <X aria-hidden />
            {focus.split("/")[1]}
          </button>
        ) : (
          <Hint label="About reasoners">Ranked by failed runs. Pick a row to chart it. Latency from every finished run, ±12%.</Hint>
        )
      }
    >
      <div className={cn(GRID, "px-2 text-meta text-muted-foreground")} aria-hidden>
        <span>Reasoner</span>
        <span className="text-right">rpm</span>
        <span className="pl-3">Errors</span>
        <span className="text-right">p50</span>
        <span className="text-right">p95</span>
        <span className="text-right">p99</span>
        <span>p95 trend</span>
        <span className="text-right">Deployed</span>
      </div>
      {rows.length === 0 ? (
        <p className="m-0 flex min-h-row items-center px-2 text-body text-muted-foreground">No runs in this window</p>
      ) : (
        <ul className="m-0 flex list-none flex-col p-0">
          {shown.map((r) => {
            const key = `${r.agent}/${r.reasoner}`;
            return <Row key={key} r={r} minutes={minutes} deployedAt={deployed.get(r.agent)} picked={focus === key} onPick={() => onFocus(focus === key ? undefined : key)} />;
          })}
        </ul>
      )}
      {rows.length > FIRST ? (
        <div className="px-2">
          <button type="button" className="af-btn" data-size="sm" onClick={() => setAll((v) => !v)} aria-expanded={all}>
            {all ? `Top ${FIRST}` : `All ${rows.length.toLocaleString()}`}
          </button>
        </div>
      ) : null}
    </Section>
  );
}
