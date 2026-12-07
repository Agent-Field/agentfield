import { Fragment, useState } from "react";
import { Link } from "react-router";
import { Brain, ChevronRight, Play, Wrench } from "lucide-react";
import { cn } from "@/lib/utils";
import { Hint, Section, SkelRows } from "@/components/kit/Kit";
import { Sparkline } from "@/components/kit/Sparkline";
import { formatDuration } from "@/utils/duration";
import type { DevDashboard, DevDashboardReasoner } from "@/services/dashboardService";
import type { AgentNode } from "@/types/agentfield";
import { failRate } from "@/pages/dashboard/devDashboard";
import { foldCells, impact } from "@/pages/dashboard/EndpointTable";
import { curlFor, rpmText, sdkCallFor } from "./nodeModel";
import { CopyChip } from "./CopyChip";

/*
 * The node's reasoners and skills as endpoints, the Dashboard's columns: rpm, error % with its sparkline,
 * p50/p95/p99 and the p95 trend, ranked by impact. Endpoints with no runs follow, so every registered one is listed.
 * A row opens its input and output schema and the two ways to call it; "Try" opens it in Playground.
 */

const GRID = "grid grid-cols-[minmax(11rem,1.6fr)_3.5rem_minmax(7rem,1fr)_3.75rem_3.75rem_3.75rem_minmax(4rem,0.7fr)_4rem] items-center gap-x-3";

type Endpoint = { id: string; kind: "reasoner" | "skill"; description?: string; input?: unknown; output?: unknown; load?: DevDashboardReasoner };

function endpoints(details: AgentNode | undefined, d: DevDashboard | undefined): Endpoint[] {
  const load = new Map((d?.reasoners ?? []).map((r) => [r.reasoner, r]));
  type Def = { id: string; description?: string; input_schema?: unknown; output_schema?: unknown };
  const out: Endpoint[] = [
    ...((details?.reasoners ?? []) as Def[]).map((r) => ({ id: r.id, kind: "reasoner" as const, description: r.description, input: r.input_schema, output: r.output_schema, load: load.get(r.id) })),
    ...((details?.skills ?? []) as Def[]).map((r) => ({ id: r.id, kind: "skill" as const, description: r.description, input: r.input_schema, output: r.output_schema, load: load.get(r.id) })),
  ];
  // A reasoner that ran but is no longer registered still shows: its runs are real.
  for (const r of d?.reasoners ?? []) if (!out.some((e) => e.id === r.reasoner)) out.push({ id: r.reasoner, kind: "reasoner", load: r });
  return out.sort((a, b) => {
    const ia = a.load ? impact(a.load) : -1;
    const ib = b.load ? impact(b.load) : -1;
    return ib - ia || (b.load?.runs ?? 0) - (a.load?.runs ?? 0) || a.id.localeCompare(b.id);
  });
}

export function NodeEndpoints({ nodeId, details, d, loading }: { nodeId: string; details?: AgentNode; d?: DevDashboard; loading: boolean }) {
  const [open, setOpen] = useState<string | null>(null);
  const list = endpoints(details, d);
  const minutes = d ? (Date.parse(d.to) - Date.parse(d.from)) / 60_000 : 1;
  return (
    <Section
      title="Endpoints"
      count={list.length ? list.length.toLocaleString() : undefined}
      actions={<Hint label="About endpoints">Ranked by failed runs. Latency ±12%. Open a row for schema.</Hint>}
    >
      <div className={cn(GRID, "px-2 text-meta text-muted-foreground")} aria-hidden>
        <span>Endpoint</span>
        <span className="text-right">rpm</span>
        <span className="pl-3">Errors</span>
        <span className="text-right">p50</span>
        <span className="text-right">p95</span>
        <span className="text-right">p99</span>
        <span>p95 trend</span>
        <span />
      </div>
      {loading && !list.length ? (
        <SkelRows count={3} label="Loading endpoints" />
      ) : list.length === 0 ? (
        <p className="m-0 flex min-h-row items-center px-2 text-body text-muted-foreground">No endpoints registered</p>
      ) : (
        <ul className="m-0 flex list-none flex-col p-0">
          {list.map((e) => (
            <Fragment key={`${e.kind}-${e.id}`}>
              <Row nodeId={nodeId} e={e} minutes={minutes} open={open === e.id} onToggle={() => setOpen(open === e.id ? null : e.id)} />
              {open === e.id ? <Schema nodeId={nodeId} e={e} /> : null}
            </Fragment>
          ))}
        </ul>
      )}
    </Section>
  );
}

function Row({ nodeId, e, minutes, open, onToggle }: { nodeId: string; e: Endpoint; minutes: number; open: boolean; onToggle: () => void }) {
  const r = e.load;
  const cells = r ? foldCells(r.cells) : [];
  const bad = r ? impact(r) : 0;
  const Icon = e.kind === "skill" ? Wrench : Brain;
  return (
    <li className={cn(GRID, "group rounded-md px-2 py-1 hover:bg-well", open && "bg-well")}>
      <button type="button" onClick={onToggle} aria-expanded={open} className="flex min-w-0 items-center gap-2 text-left outline-none focus-visible:underline" title={e.description || e.id}>
        <ChevronRight aria-hidden className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform duration-fill ease-lang", open && "rotate-90")} />
        <Icon aria-label={e.kind} className="size-3.5 shrink-0 text-muted-foreground" />
        <span className="truncate text-body font-medium text-foreground" translate="no">
          {e.id}
        </span>
      </button>
      <span className="af-figure text-right text-body">{r ? rpmText(r.runs, minutes) : ""}</span>
      <span className="flex min-w-0 items-center gap-2">
        <span className={cn("af-figure w-12 shrink-0 text-right text-body", bad ? "text-status-error" : "text-muted-foreground")} title={r ? `${bad.toLocaleString()} of ${r.runs.toLocaleString()} runs` : undefined}>
          {r ? failRate(bad, r.runs) : "—"}
        </span>
        {r ? <Sparkline data={cells.map((c) => c.runs)} failed={cells.map((c) => c.failed)} stretch height={18} className="min-w-0 flex-1" label={`${e.id}: ${r.runs.toLocaleString()} runs, ${bad.toLocaleString()} failed`} /> : null}
      </span>
      <span className="af-figure text-right text-body text-muted-foreground">{r ? formatDuration(r.p50_ms) : ""}</span>
      <span className="af-figure text-right text-body">{r ? formatDuration(r.p95_ms) : ""}</span>
      <span className="af-figure text-right text-body text-muted-foreground">{r ? formatDuration(r.p99_ms) : ""}</span>
      {r ? (
        <Sparkline data={cells.map((c) => c.p95)} stretch height={18} className="min-w-0" label={`${e.id}: p95 per slice, worst ${formatDuration(Math.max(0, ...cells.map((c) => c.p95)))}`} />
      ) : (
        <span />
      )}
      <span className="flex justify-end">
        <Link to={`/playground/${nodeId}.${e.id}`} className="af-btn opacity-0 group-hover:opacity-100 focus-visible:opacity-100 [@media(hover:none)]:opacity-100" data-size="sm" aria-label={`Try ${e.id} in Playground`}>
          <Play aria-hidden />
          Try
        </Link>
      </span>
    </li>
  );
}

function SchemaBlock({ label, value }: { label: string; value: unknown }) {
  const text = value && typeof value === "object" && Object.keys(value as object).length ? JSON.stringify(value, null, 2) : "";
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-meta text-muted-foreground">{label}</span>
      {text ? (
        <pre className="m-0 max-h-56 overflow-auto overscroll-contain rounded-md bg-panel px-2 py-1.5 font-mono text-meta text-foreground">{text}</pre>
      ) : (
        <span className="text-meta text-muted-foreground">Not declared</span>
      )}
    </div>
  );
}

function Schema({ nodeId, e }: { nodeId: string; e: Endpoint }) {
  const curl = curlFor(window.location.origin, nodeId, e.id);
  const sdk = sdkCallFor(nodeId, e.id);
  return (
    <li className="mb-1 grid gap-3 rounded-b-md bg-well px-8 pb-3 pt-1 md:grid-cols-[1fr_1fr_minmax(0,16rem)]">
      <SchemaBlock label="Input" value={e.input} />
      <SchemaBlock label="Output" value={e.output} />
      <div className="flex min-w-0 flex-col gap-1">
        <span className="text-meta text-muted-foreground">Call</span>
        <CallLine label="curl" value={curl} />
        <CallLine label="SDK" value={sdk} />
        <Link to={`/playground/${nodeId}.${e.id}`} className="af-btn self-start" data-size="sm">
          <Play aria-hidden />
          Open in Playground
        </Link>
      </div>
    </li>
  );
}

function CallLine({ label, value }: { label: string; value: string }) {
  return (
    <span className="flex min-w-0 items-center gap-1 rounded-md bg-panel py-0.5 pl-2">
      <span className="w-8 shrink-0 text-meta text-muted-foreground">{label}</span>
      <code className="min-w-0 flex-1 truncate font-mono text-meta text-foreground" title={value}>
        {value.split("\n")[0]}
      </code>
      <CopyChip bare label={label} value={value} />
    </span>
  );
}
