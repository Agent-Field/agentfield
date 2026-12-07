import { useMemo } from "react";
import { cn } from "@/lib/utils";
import { agentInk } from "./agentInk";
import { BAD, type CallNode, type TraceModel } from "./traceModel";
import { formatDuration } from "@/utils/duration";

/**
 * Every reasoner on every agent node, with how often it ran, how often it failed and how long it took: the
 * aggregate view of a run, sorted by the time each spent itself. Picking a row opens its slowest call.
 */
export function ReasonerTable({ model, selectedId, onSelect }: { model: TraceModel; selectedId: string | null; onSelect: (id: string) => void }) {
  const rows = useMemo(() => {
    const by = new Map<string, CallNode[]>();
    for (const n of model.byId.values()) {
      const k = `${n.step.agent_node_id}.${n.step.reasoner_id}`;
      const l = by.get(k);
      if (l) l.push(n);
      else by.set(k, [n]);
    }
    return [...by.entries()]
      .map(([k, list]) => {
        const d = list.map((n) => n.endMs - n.startMs).sort((a, b) => a - b);
        const pick = (p: number) => d[Math.min(d.length - 1, Math.max(0, Math.ceil(p * d.length) - 1))];
        const slowest = list.reduce((a, b) => (b.endMs - b.startMs > a.endMs - a.startMs ? b : a));
        return {
          k,
          agent: list[0].step.agent_node_id,
          reasoner: list[0].step.reasoner_id,
          calls: list.length,
          failed: list.filter((n) => BAD.has(n.status)).length,
          p50: pick(0.5),
          p95: pick(0.95),
          own: list.reduce((s, n) => s + n.selfMs, 0),
          slowest,
          hasSelected: list.some((n) => n.id === selectedId),
        };
      })
      .sort((a, b) => b.own - a.own);
  }, [model, selectedId]);
  return (
    <div className="min-h-0 flex-1 overflow-auto">
      <table className="w-full border-separate border-spacing-0 text-body">
        <thead className="sticky top-0 bg-background text-meta text-muted-foreground">
          <tr>
            <th className="px-2 py-1.5 text-left font-normal">Reasoner</th>
            <th className="px-2 py-1.5 text-right font-normal">Calls</th>
            <th className="px-2 py-1.5 text-right font-normal">Failed</th>
            <th className="px-2 py-1.5 text-right font-normal">p50</th>
            <th className="px-2 py-1.5 text-right font-normal">p95</th>
            <th className="px-2 py-1.5 text-right font-normal">Own time</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.k}
              onClick={() => onSelect(r.slowest.id)}
              className={cn("cursor-default transition-colors duration-fill ease-lang hover:bg-accent", r.hasSelected && "bg-press")}
            >
              <td className="rounded-l-lg px-2 py-1.5">
                <span className="flex min-w-0 items-center gap-2">
                  <span className="h-0.5 w-2.5 shrink-0 rounded-full" style={{ background: agentInk(model, r.agent) }} aria-hidden />
                  {/* The row is the pointer target; this button is the keyboard and screen-reader one. */}
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelect(r.slowest.id);
                    }}
                    aria-label={`${r.reasoner} on ${r.agent}: open its slowest call`}
                    className="truncate rounded-sm font-medium focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    {r.reasoner}
                  </button>
                  <span className="truncate text-meta text-muted-foreground">{r.agent}</span>
                </span>
              </td>
              <td className="af-figure px-2 text-right">{r.calls}</td>
              <td className={cn("af-figure px-2 text-right", r.failed ? "text-status-error" : "text-muted-foreground")}>{r.failed}</td>
              <td className="af-figure px-2 text-right">{formatDuration(r.p50)}</td>
              <td className="af-figure px-2 text-right">{formatDuration(r.p95)}</td>
              <td className="af-figure rounded-r-lg px-2 text-right">{formatDuration(r.own)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
