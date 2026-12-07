import { useCallback, useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  MiniMap,
  Panel,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import { Minus, Plus, Scan } from "lucide-react";
import { buildFleetGraph, failShare, upstreamOf, type FleetEdge, type FleetEdgeIn, type FleetGraph, type FleetNodeIn } from "@/components/graph/fleetGraphModel";
import { cn } from "@/lib/utils";
import { CARD_H, CARD_W, FlowCard, formatMs, type FlowCardData } from "./FlowCard";
import { FlowEdge } from "./FlowEdge";
import "./flow.css";

/*
 * The fleet map: every agent node as one card, an edge for each caller → callee pair in the window. Edge width is
 * calls, red edges carry failures. Selecting a node keeps its callers, callees and everything upstream of it
 * (what would lose a callee if it went down) inked, and the side list says the numbers for each pair.
 */

const SPEC = { colW: CARD_W + 120, rowH: 92 };
/** Past this many nodes the map draws a minimap and only what is on screen. */
const BIG = 40;
/** Past this many edges, labels show only for the selection's own edges. */
const LABEL_MAX = 40;

const nodeTypes = { card: FlowCard };
const edgeTypes = { flow: FlowEdge };

function elements(g: FleetGraph, selected: string | null): { nodes: Node[]; edges: Edge[]; up: Set<string> } {
  const up = selected ? upstreamOf(g, selected) : new Set<string>();
  const near = new Set<string>();
  if (selected) {
    const s = g.byId.get(selected);
    s?.in.forEach((e) => near.add(e.from.node));
    s?.out.forEach((e) => near.add(e.to.node));
  }
  const keep = selected ? new Set([selected, ...up, ...near]) : null;
  const nodes: Node[] = g.nodes.map((n) => {
    const data: FlowCardData = {
      kind: "call",
      key: n.node,
      agent: n.node,
      title: n.node,
      meta: n.calls ? `${n.calls.toLocaleString()} calls · p95 ${formatMs(n.p95_ms)}` : "idle",
      alert: n.failed ? `${failShare(n.failed, n.calls)} failed` : undefined,
      badge: n.runs ? "entry" : undefined,
      ring: up.has(n.node) ? "warning" : undefined,
      isDimmed: keep ? !keep.has(n.node) : false,
      dir: "LR",
    };
    return { id: n.node, type: "card", position: { x: n.x, y: n.y }, initialWidth: CARD_W, initialHeight: CARD_H.call, selected: n.node === selected, data };
  });
  const labelAll = g.edges.length <= LABEL_MAX;
  const edges: Edge[] = g.edges.map((e) => {
    const mine = !!selected && (e.caller === selected || e.callee === selected);
    const onPath = !!keep && keep.has(e.caller) && keep.has(e.callee);
    const share = failShare(e.failed, e.calls);
    return {
      id: `${e.caller}→${e.callee}`,
      source: e.caller,
      target: e.callee,
      type: "flow",
      data: {
        label: labelAll || mine ? `${e.calls.toLocaleString()}${share ? ` · ${share}` : ""}` : undefined,
        width: 1.5 + 4.5 * Math.sqrt(e.calls / g.maxCalls),
        tone: e.failed > 0 ? "bad" : undefined,
        emphasis: keep && !onPath ? "muted" : mine ? "focus" : "default",
      },
    };
  });
  return { nodes, edges, up };
}

export interface FleetMapProps {
  nodes: FleetNodeIn[];
  edges: FleetEdgeIn[];
  /** Registered nodes, so idle ones still get a card. */
  registered: string[];
  onOpenNode: (id: string) => void;
}

export function FleetMap(props: FleetMapProps) {
  return (
    <ReactFlowProvider>
      <FleetMapInner {...props} />
    </ReactFlowProvider>
  );
}

function FleetMapInner({ nodes: nodesIn, edges: edgesIn, registered, onOpenNode }: FleetMapProps) {
  const flow = useReactFlow();
  const [selected, setSelected] = useState<string | null>(null);
  // Registered nodes with no calls in the window go in one line under the table, not in the map.
  const g = useMemo(() => buildFleetGraph(nodesIn, edgesIn, SPEC), [nodesIn, edgesIn]);
  const idle = useMemo(() => registered.filter((id) => !g.byId.has(id)).sort(), [registered, g]);
  const { nodes, edges, up } = useMemo(() => elements(g, selected), [g, selected]);
  const big = g.nodes.length > BIG;

  const sel = selected ? g.byId.get(selected) : undefined;
  const pairs: FleetEdge[] = sel ? [...sel.out, ...sel.in] : [...g.edges].sort((a, b) => b.calls - a.calls);

  const onKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === "Escape") setSelected(null);
    },
    [],
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 lg:flex-row">
      <div
        tabIndex={0}
        onKeyDown={onKeyDown}
        role="application"
        aria-label={`Fleet map: ${g.nodes.length} agent nodes, ${g.edges.length} caller to callee pairs. Escape clears the selection.`}
        className="relative min-h-[28rem] min-w-0 flex-1 overflow-hidden rounded-lg bg-muted/30 outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <ReactFlow
          fitView
          fitViewOptions={{ padding: 0.12, maxZoom: 1 }}
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodeClick={(_, n) => setSelected((s) => (s === n.id ? null : n.id))}
          onNodeDoubleClick={(_, n) => onOpenNode(n.id)}
          onPaneClick={() => setSelected(null)}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          zoomOnDoubleClick={false}
          onlyRenderVisibleElements={big}
          minZoom={0.05}
          maxZoom={2}
          proOptions={{ hideAttribution: true }}
        >
          <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="var(--border)" />
          <Panel position="top-left" className="flex items-center gap-0.5 rounded-lg bg-card/95 p-0.5 shadow-sm">
            <button type="button" className="af-icon-btn size-8" aria-label="Fit to screen" title="Fit to screen" onClick={() => void flow.fitView({ padding: 0.12, duration: 250, maxZoom: 1 })}>
              <Scan className="size-4" aria-hidden />
            </button>
            <button type="button" className="af-icon-btn size-8" aria-label="Zoom in" onClick={() => void flow.zoomIn({ duration: 150 })}>
              <Plus className="size-4" aria-hidden />
            </button>
            <button type="button" className="af-icon-btn size-8" aria-label="Zoom out" onClick={() => void flow.zoomOut({ duration: 150 })}>
              <Minus className="size-4" aria-hidden />
            </button>
          </Panel>
          <Panel position="bottom-left" className="flex items-center gap-3 rounded-md bg-card/90 px-2 py-1 text-meta text-muted-foreground shadow-sm">
            <span className="flex items-center gap-1.5">
              <svg width="22" height="8" aria-hidden>
                <line x1="1" y1="4" x2="21" y2="4" stroke="hsl(var(--muted-foreground))" strokeWidth="1.5" />
              </svg>
              <svg width="22" height="8" aria-hidden>
                <line x1="1" y1="4" x2="21" y2="4" stroke="hsl(var(--muted-foreground))" strokeWidth="5" strokeLinecap="round" />
              </svg>
              Width is calls
            </span>
            <span className="flex items-center gap-1.5">
              <svg width="22" height="8" aria-hidden>
                <line x1="1" y1="4" x2="21" y2="4" stroke="hsl(var(--status-error))" strokeWidth="2.5" />
              </svg>
              Has failures
            </span>
            {selected ? (
              <span className="flex items-center gap-1.5">
                <span className="size-3 rounded-sm" style={{ boxShadow: "0 0 0 2px hsl(var(--status-warning) / 0.55)" }} aria-hidden />
                Depends on {selected}
              </span>
            ) : null}
          </Panel>
          {big ? (
            <MiniMap
              pannable
              zoomable
              position="bottom-right"
              ariaLabel="Overview of the fleet map"
              className="!rounded-lg !border !border-border !bg-card !shadow-sm"
              maskColor="hsl(var(--foreground) / 0.06)"
              nodeBorderRadius={6}
              nodeColor={(n) => ((n.data as FlowCardData).alert ? "hsl(var(--status-error))" : "hsl(var(--muted-foreground) / 0.45)")}
            />
          ) : null}
        </ReactFlow>
      </div>

      {/* The table twin: the pairs behind the edges, or the selected node's own. */}
      <aside className="flex min-h-0 w-full shrink-0 flex-col rounded-lg bg-card lg:w-[22rem]" aria-label={sel ? `${sel.node}: callers and callees` : "Busiest pairs"}>
        <div className="flex items-baseline justify-between gap-2 px-3 pb-1 pt-3">
          <h2 className="m-0 truncate text-body font-semibold">{sel ? sel.node : "Busiest pairs"}</h2>
          {sel ? (
            <button type="button" className="af-btn" data-size="sm" onClick={() => onOpenNode(sel.node)}>
              Open node
            </button>
          ) : null}
        </div>
        {sel ? (
          <p className="m-0 px-3 pb-2 text-meta text-muted-foreground">
            {up.size ? `${up.size} node${up.size === 1 ? "" : "s"} upstream would lose a callee if it went down.` : "Nothing calls it in this window."}
          </p>
        ) : null}
        <div className="min-h-0 flex-1 overflow-auto">
          <table className="w-full border-collapse text-meta">
            <thead className="sticky top-0 bg-card text-left text-muted-foreground">
              <tr>
                <th className="px-3 py-1.5 font-medium">Caller → callee</th>
                <th className="px-1 py-1.5 text-right font-medium">Calls</th>
                <th className="px-1 py-1.5 text-right font-medium">Failed</th>
                <th className="px-3 py-1.5 text-right font-medium">p95</th>
              </tr>
            </thead>
            <tbody>
              {pairs.slice(0, 200).map((e) => (
                <tr key={`${e.caller}→${e.callee}`} className="border-t border-border/50">
                  <td className="max-w-0 truncate px-3 py-1.5" title={`${e.caller} → ${e.callee} · p50 ${formatMs(e.p50_ms)}`}>
                    {e.caller} <span className="text-muted-foreground">→</span> {e.callee}
                  </td>
                  <td className="af-figure px-1 py-1.5 text-right">{e.calls.toLocaleString()}</td>
                  <td className={cn("af-figure px-1 py-1.5 text-right", e.failed ? "text-status-error" : "text-muted-foreground")}>{failShare(e.failed, e.calls) || "0"}</td>
                  <td className="af-figure px-3 py-1.5 text-right">{formatMs(e.p95_ms)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {pairs.length === 0 ? <p className="m-0 px-3 py-4 text-meta text-muted-foreground">No calls between agent nodes in this window.</p> : null}
          {!sel && idle.length ? (
            <p className="m-0 border-t border-border/50 px-3 py-2.5 text-meta text-muted-foreground">
              <span className="text-foreground">{idle.length} idle:</span> {idle.join(", ")}
            </p>
          ) : null}
        </div>
      </aside>
    </div>
  );
}
