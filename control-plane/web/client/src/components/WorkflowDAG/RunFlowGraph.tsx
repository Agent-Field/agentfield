import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useSearchParams } from "react-router";
import {
  Background,
  BackgroundVariant,
  MiniMap,
  Panel,
  ReactFlow,
  ReactFlowProvider,
  useNodesInitialized,
  useReactFlow,
  type Node,
  type NodeMouseHandler,
} from "@xyflow/react";
import { Maximize2, Minimize2 } from "lucide-react";
import { BAD, type CallNode, type TraceModel } from "@/components/runDetail/traceModel";
import { buildCallGraph, nodeForCall, type GraphNode } from "@/components/graph/callGraphModel";
import {
  MODES,
  failurePath,
  firstFailure,
  flowElements,
  graphMode,
  keysForCalls,
  parseOpen,
  serializeOpen,
  stepForKey,
  stepFrom,
} from "@/components/graph/runFlow";
import { cn } from "@/lib/utils";
import { AgentLegend } from "./AgentLegend";
import { BlockLabels, FlowBlock, FlowCard, GroupToggleContext, type FlowCardData } from "./FlowCard";
import { FlowEdge } from "./FlowEdge";
import "./flow.css";

/*
 * The run's Graph tab: the same React Flow cards and edges as before, with the layout chosen by the run's size
 * (see runFlow.ts). It shares the run page's selection, search, critical path and agent focus with the
 * waterfall, so picking a call in either view picks it in both. Opened groups live in the URL (?graph=).
 */

const SEP = "␟";

const nodeTypes = { card: FlowCard, block: FlowBlock };
const edgeTypes = { flow: FlowEdge };

/** The call a card stands for when it is picked: its first failure, else its slowest call. */
function representative(n: GraphNode): CallNode {
  let slow = n.calls[0];
  for (const c of n.calls) {
    if (BAD.has(c.status)) return c;
    if (c.endMs - c.startMs > slow.endMs - slow.startMs) slow = c;
  }
  return slow;
}

export interface RunFlowGraphProps {
  model: TraceModel;
  selectedId: string | null;
  onSelect: (id: string) => void;
  /** Call ids on the critical path, when the toolbar's toggle is on. */
  critical: Set<string> | null;
  /** Call ids matching the toolbar's search. */
  match: Set<string> | null;
  /** The agent node the toolbar focuses, if any. */
  focusAgent: string | null;
}

export function RunFlowGraph(props: RunFlowGraphProps) {
  return (
    <ReactFlowProvider>
      <RunFlowGraphInner {...props} />
    </ReactFlowProvider>
  );
}

function RunFlowGraphInner({ model, selectedId, onSelect, critical, match, focusAgent }: RunFlowGraphProps) {
  const mode = graphMode(model.size);
  const spec = MODES[mode];
  const flow = useReactFlow();
  const initialized = useNodesInitialized();
  const [params, setParams] = useSearchParams();
  const [expanded, setExpanded] = useState(false);
  const [agentFilter, setAgentFilter] = useState<string | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  // ?calls=all draws every call: no grouping, culled to what is on screen.
  const all = params.get("calls") === "all";
  const setAll = useCallback(
    (on: boolean) =>
      setParams(
        (p) => {
          const n = new URLSearchParams(p);
          if (on) n.set("calls", "all");
          else n.delete("calls");
          n.delete("graph");
          return n;
        },
        { replace: true },
      ),
    [setParams],
  );
  const openParam = params.get("graph");
  const open = useMemo(() => parseOpen(openParam), [openParam]);
  const setOpen = useCallback(
    (next: Set<string>) =>
      setParams(
        (p) => {
          const n = new URLSearchParams(p);
          const s = serializeOpen(next);
          if (s) n.set("graph", s);
          else n.delete("graph");
          return n;
        },
        { replace: true },
      ),
    [setParams],
  );

  const graph = useMemo(
    () => buildCallGraph(model, all ? new Set() : open, { colW: 1, rowH: 1, groupMin: all ? Infinity : spec.groupMin }),
    [model, open, all, spec.groupMin],
  );

  // Cards drawn one by one because their group is open, mapped to that group, so they can fold back.
  const openedFrom = useMemo(() => {
    const m = new Map<string, string>();
    for (const n of graph.nodes) {
      if (!n.parent) continue;
      const g = n.more ? n.key.replace(/#more$/, "") : `${n.parent.key}/${n.agent}${SEP}${n.reasoner}`;
      if (open.has(g)) m.set(n.key, g);
    }
    return m;
  }, [graph, open]);

  // The group just opened, so the view can frame its calls once they are drawn.
  const justOpened = useRef<string | null>(null);
  const toggle = useCallback(
    (key: string) => {
      const next = new Set(open);
      if (next.has(key)) next.delete(key);
      else {
        next.add(key);
        justOpened.current = key;
      }
      setOpen(next);
    },
    [open, setOpen],
  );

  const selectedKey = selectedId ? nodeForCall(graph, selectedId)?.key : undefined;
  const criticalKeys = useMemo(() => (critical ? keysForCalls(graph, critical) : null), [graph, critical]);
  const agent = focusAgent ?? agentFilter;
  const matchKeys = useMemo(() => {
    if (match) return keysForCalls(graph, match);
    if (agent) return new Set(graph.nodes.filter((n) => n.agent === agent).map((n) => n.key));
    return null;
  }, [graph, match, agent]);

  const { nodes, edges } = useMemo(
    () => flowElements(graph, { mode, selectedKey, critical: criticalKeys, match: matchKeys, openedFrom, packed: all || graph.nodes.length > 150 }),
    [graph, mode, selectedKey, criticalKeys, matchKeys, openedFrom, all],
  );

  // Fit on open, once per run and mode, and again while the pane settles its size, until the reader moves the
  // view. A failed run opens on its failure path instead.
  const touched = useRef(false);
  const fittedFor = useRef<string | null>(null);
  const fitOptions = useMemo(() => {
    const failed = BAD.has(model.root.status) && model.failures.length > 0;
    const path = failed ? failurePath(graph) : null;
    if (path && path.size > 1) return { nodes: [...path].map((id) => ({ id })), padding: 0.25, maxZoom: 1 };
    return { padding: mode === "tiny" ? 0.3 : 0.15, maxZoom: 1 };
    // Only the run and mode decide the opening view; opening a group keeps the reader's view.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.root.id, mode, all]);
  const fit = useCallback(() => void flow.fitView({ ...fitOptions, duration: 0 }), [flow, fitOptions]);
  useEffect(() => {
    touched.current = false;
    fittedFor.current = `${model.root.id}:${mode}`;
  }, [model.root.id, mode]);
  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      if (!touched.current && fittedFor.current) requestAnimationFrame(fit);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fit]);

  // A call picked elsewhere (the waterfall, the failure stepper) is brought on screen at the current zoom.
  // The selection the graph opened with is already in the fitted view; only later picks move it.
  const lastKey = useRef<string | undefined>(selectedKey);
  useEffect(() => {
    if (!selectedKey || selectedKey === lastKey.current || !initialized) return;
    lastKey.current = selectedKey;
    const n = flow.getInternalNode(selectedKey);
    const el = wrapRef.current;
    if (!n || !el) return;
    const { x, y, zoom } = flow.getViewport();
    const w = n.measured.width ?? 280;
    const h = n.measured.height ?? 100;
    const sx = n.internals.positionAbsolute.x * zoom + x;
    const sy = n.internals.positionAbsolute.y * zoom + y;
    const inView = sx >= 0 && sy >= 0 && sx + w * zoom <= el.clientWidth && sy + h * zoom <= el.clientHeight;
    if (!inView) {
      const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      void flow.setCenter(n.internals.positionAbsolute.x + w / 2, n.internals.positionAbsolute.y + h / 2, { zoom: Math.max(zoom, 0.7), duration: reduce ? 0 : 300 });
    }
  }, [selectedKey, initialized, flow, nodes]);

  // Frame an opened group: its calls, their block and the card they hang from. Bounds come from our own
  // positions, so the fit does not wait for React Flow to measure the new cards.
  useEffect(() => {
    const key = justOpened.current;
    if (!key) return;
    const ids = new Set([...openedFrom].filter(([, g]) => g === key).map(([k]) => k));
    if (!ids.size) return;
    justOpened.current = null;
    const parent = graph.byKey.get([...ids][0])?.parent?.key;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const n of nodes) {
      const inBlock = n.type === "block" && parent && n.id === `${parent}#block`;
      if (!ids.has(n.id) && n.id !== parent && !inBlock) continue;
      const w = n.width ?? n.initialWidth ?? 0;
      const h = n.height ?? n.initialHeight ?? 0;
      x0 = Math.min(x0, n.position.x);
      y0 = Math.min(y0, n.position.y);
      x1 = Math.max(x1, n.position.x + w);
      y1 = Math.max(y1, n.position.y + h);
    }
    if (!Number.isFinite(x0)) return;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    requestAnimationFrame(() => void flow.fitBounds({ x: x0, y: y0, width: x1 - x0, height: y1 - y0 }, { padding: 0.1, duration: reduce ? 0 : 300 }));
  }, [openedFrom, nodes, graph, flow]);

  // A search that lands inside a closed group opens nothing; the group card carries the match.
  const pick = useCallback(
    (key: string) => {
      const n = graph.byKey.get(key);
      if (n) onSelect(representative(n).id);
    },
    [graph, onSelect],
  );

  const onNodeClick: NodeMouseHandler<Node> = useCallback((_, node) => pick(node.id), [pick]);
  const onNodeDoubleClick: NodeMouseHandler<Node> = useCallback(
    (_, node) => {
      const n = graph.byKey.get(node.id);
      if (!n) return;
      if (n.group) toggle(n.key);
      else if (openedFrom.has(n.key)) toggle(openedFrom.get(n.key)!);
    },
    [graph, toggle, openedFrom],
  );

  const onKeyDown = useCallback(
    (e: ReactKeyboardEvent<HTMLDivElement>) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === "Escape" && expanded) {
        setExpanded(false);
        return;
      }
      if (!selectedKey) return;
      const step = stepForKey(spec.dir, e.key);
      if (step) {
        const to = stepFrom(graph, selectedKey, step);
        if (to) pick(to);
        e.preventDefault();
        return;
      }
      if (e.key === "Enter" || e.key === " ") {
        const n = graph.byKey.get(selectedKey);
        if (n?.group) toggle(n.key);
        else if (openedFrom.has(selectedKey)) toggle(openedFrom.get(selectedKey)!);
        e.preventDefault();
      }
    },
    [selectedKey, spec.dir, graph, pick, toggle, openedFrom, expanded],
  );

  const legendNodes = useMemo(() => [...new Set(graph.nodes.map((n) => n.agent))].map((a) => ({ id: a, position: { x: 0, y: 0 }, data: { agent_node_id: a } }) as Node), [graph]);
  const fail = useMemo(() => firstFailure(graph), [graph]);
  const foldKey = selectedKey ? openedFrom.get(selectedKey) : undefined;
  const cards = graph.nodes.length;

  return (
    <GroupToggleContext.Provider value={toggle}>
      <div className={cn("flex min-h-0 flex-1 flex-col", expanded && "fixed inset-0 z-[100] bg-background p-3")}>
        <div
          ref={wrapRef}
          tabIndex={0}
          onKeyDown={onKeyDown}
          role="application"
          aria-label={`Call graph: ${model.size} calls in ${cards} cards. Arrow keys follow the edges from the selected call; Enter opens or folds a group.`}
          aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown Enter"
          className="relative flex min-h-[22rem] flex-1 flex-col overflow-hidden rounded-lg bg-muted/30 outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <ReactFlow
            key={`${model.root.id}:${mode}:${all}`}
            fitView
            fitViewOptions={fitOptions}
            className="min-h-[280px] w-full flex-1"
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            onNodeClick={onNodeClick}
            onNodeDoubleClick={onNodeDoubleClick}
            onMoveStart={(e) => {
              // Only a reader's pan or zoom stops the auto-fit; our own fitView passes no event.
              if (e) touched.current = true;
            }}
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
            zoomOnDoubleClick={false}
            onlyRenderVisibleElements={graph.nodes.length > 80}
            minZoom={0.05}
            maxZoom={2}
            proOptions={{ hideAttribution: true }}
          >
            <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="var(--border)" />
            <Panel position="top-left" className="z-30">
              <AgentLegend
                layout="embedded"
                nodes={legendNodes}
                selectedAgent={agentFilter}
                onAgentFilter={setAgentFilter}
                onFitView={() => void flow.fitView({ padding: 0.15, duration: 250, maxZoom: 1 })}
                onZoomIn={() => void flow.zoomIn({ duration: 150 })}
                onZoomOut={() => void flow.zoomOut({ duration: 150 })}
              />
            </Panel>
            <Panel position="top-right" className="z-30 flex items-center gap-1.5">
              {mode !== "tiny" ? (
                <span className="af-figure rounded-md bg-card/90 px-2 py-1 text-meta text-muted-foreground shadow-sm" title="Repeated sibling calls draw as one ×N card">
                  {model.size} calls · {cards} {cards === 1 ? "card" : "cards"}
                </span>
              ) : null}
              {fail ? (
                <button type="button" className="af-btn bg-card/90 text-status-error shadow-sm" data-size="sm" onClick={() => pick(fail.key)} title="Select the deepest failing call and bring it on screen">
                  Show failure
                </button>
              ) : null}
              {mode !== "tiny" ? (
                <button
                  type="button"
                  className={cn("af-btn bg-card/90 shadow-sm", all && "bg-press")}
                  data-size="sm"
                  aria-pressed={all}
                  onClick={() => setAll(!all)}
                  title={all ? "Fold repeated calls back into ×N cards" : `Draw all ${model.size} calls, one card each`}
                >
                  {all ? "Group repeats" : "Show every call"}
                </button>
              ) : null}
              {all ? null : foldKey ? (
                <button type="button" className="af-btn bg-card/90 shadow-sm" data-size="sm" onClick={() => toggle(foldKey)}>
                  Fold group
                </button>
              ) : open.size > 0 ? (
                <button type="button" className="af-btn bg-card/90 shadow-sm" data-size="sm" onClick={() => setOpen(new Set())}>
                  Fold all
                </button>
              ) : null}
              <button
                type="button"
                className="af-icon-btn size-8 bg-card/90 shadow-sm"
                aria-label={expanded ? "Exit full screen (Esc)" : "Full screen"}
                title={expanded ? "Exit full screen (Esc)" : "Full screen"}
                onClick={() => setExpanded((v) => !v)}
              >
                {expanded ? <Minimize2 className="size-4" aria-hidden /> : <Maximize2 className="size-4" aria-hidden />}
              </button>
            </Panel>
            {spec.minimap ? (
              <MiniMap
                pannable
                zoomable
                position="bottom-right"
                ariaLabel="Overview of the call graph"
                style={{ width: 168, height: 112 }}
                className="!rounded-lg !border !border-border !bg-card !shadow-sm"
                maskColor="hsl(var(--foreground) / 0.06)"
                nodeBorderRadius={6}
                nodeColor={(n) => {
                  if (n.type === "block") return "hsl(var(--foreground) / 0.06)";
                  const d = n.data as FlowCardData;
                  if ((d.failed ?? 0) + (d.timedOut ?? 0) > 0 || (d.status && BAD.has(d.status))) return "hsl(var(--status-error))";
                  return "hsl(var(--muted-foreground) / 0.45)";
                }}
              />
            ) : null}
          <BlockLabels nodes={nodes} />
          </ReactFlow>
        </div>
      </div>
    </GroupToggleContext.Provider>
  );
}
