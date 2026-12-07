import { useMemo } from "react";
import { ListTree } from "lucide-react";
import { IconCount } from "@/components/kit/Kit";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import { identityStyle } from "@/components/kit/identity";
import { formatDuration } from "@/utils/duration";
import { BAD, type TraceModel } from "./traceModel";

/**
 * Where the run's time went, by agent node: each node's face, its calls and failures, and a bar of its own working
 * time (time with none of its own calls running) against the busiest node. Under the waterfall, so a short run's
 * page carries its shape instead of empty space. A row finds that node's calls.
 */
export function AgentBreakdown({ model, onPick, onFocus }: { model: TraceModel; onPick: (agent: string) => void; onFocus: (agent: string | null) => void }) {
  const rows = useMemo(() => {
    const m = new Map<string, { calls: number; failed: number; selfMs: number }>();
    for (const n of model.byId.values()) {
      const a = n.step.agent_node_id;
      const c = m.get(a) ?? { calls: 0, failed: 0, selfMs: 0 };
      c.calls += 1;
      if (BAD.has(n.status)) c.failed += 1;
      c.selfMs += Math.max(0, n.selfMs);
      m.set(a, c);
    }
    return model.agents.map((a) => ({ agent: a, ...m.get(a)! })).sort((x, y) => y.selfMs - x.selfMs);
  }, [model]);
  const max = Math.max(1, ...rows.map((r) => r.selfMs));
  if (rows.length === 0) return null;
  return (
    <section aria-labelledby="run-by-node" className="mt-4 flex shrink-0 flex-col gap-1">
      <h3 id="run-by-node" className="af-label m-0 px-2">
        By agent node
      </h3>
      <ul className="af-rows" onPointerLeave={() => onFocus(null)}>
        {rows.map((r) => (
          <li key={r.agent} style={identityStyle(r.agent)}>
            <button
              type="button"
              className="af-row !min-h-row-dense w-full !grid-cols-[auto_minmax(8rem,14rem)_minmax(0,1fr)_auto] text-left"
              onPointerEnter={() => onFocus(r.agent)}
              onFocus={() => onFocus(r.agent)}
              onBlur={() => onFocus(null)}
              onClick={() => onPick(r.agent)}
              title={`Find ${r.agent}'s calls`}
            >
              <NodeAvatar id={r.agent} size="sm" />
              <span className="flex min-w-0 items-center gap-2">
                <span className="af-row-title truncate" translate="no">
                  {r.agent}
                </span>
                <IconCount icon={ListTree} count={r.calls} noun="call" />
                {r.failed ? <StatusChip status="failed" label={r.failed.toLocaleString()} quiet /> : null}
              </span>
              <span className="flex h-1.5 min-w-0 overflow-hidden rounded-full bg-rule/70" aria-hidden>
                <span className="h-full rounded-full" style={{ width: `${Math.max(1, (r.selfMs / max) * 100)}%`, background: "var(--id-mark)" }} />
              </span>
              <span className="af-row-end w-16" title="Own working time: no call of its own running">
                {formatDuration(r.selfMs)}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
