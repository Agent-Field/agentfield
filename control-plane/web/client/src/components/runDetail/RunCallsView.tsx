import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type RefObject } from "react";
import { useSearchParams } from "react-router";
import { ChevronDown, ChevronUp, Search, X } from "lucide-react";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { RunFlowGraph } from "@/components/WorkflowDAG/RunFlowGraph";
import { cn } from "@/lib/utils";
import { normalizeExecutionStatus } from "@/utils/status";
import type { WorkflowDAGLightweightResponse } from "@/types/workflows";
import { AGENT_HUES } from "./agentInk";
import { CallDetail, type CallActions } from "./CallDetail";
import { ReasonerTable } from "./ReasonerTable";
import { TraceMinimap } from "./TraceMinimap";
import { TraceWaterfall, ROW_PX } from "./TraceWaterfall";
import { AgentBreakdown } from "./AgentBreakdown";
import { RunLogView } from "./RunLogView";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import {
  BAD,
  buildAxis,
  criticalPath,
  defaultFolds,
  flattenRows,
  formatOffset,
  reveal,
  searchCalls,
  type FoldState,
  type RefusalIndex,
  type TraceModel,
  treeWidthPx,
} from "./traceModel";

type CallsView = "timeline" | "reasoners" | "graph" | "logs";

/** Below this many calls the whole run already fits the plot, so the time window would be noise. */
const MINIMAP_MIN_CALLS = 12;

const TERMINAL = new Set(["succeeded", "failed", "cancelled", "timeout"]);

/**
 * The calls of a run and the selected call, side by side. One toolbar row holds everything that changes what the
 * left side shows (the view, a search, the failures, the critical path); the time window under it zooms the plot
 * and hides idle stretches. The right side is always the selected call. Views: Timeline (the call tree on one
 * time axis), Reasoners (each reasoner's counts and p50/p95), Graph (who called whom).
 */
export function RunCallsView({
  dag,
  model,
  selectedId,
  onSelect,
  relatedNodeIds,
  actions,
  searchRef,
  refusals,
  errorAboveId,
  onShowError,
}: {
  dag: WorkflowDAGLightweightResponse;
  model: TraceModel;
  selectedId: string | null;
  onSelect: (id: string) => void;
  relatedNodeIds: string[];
  actions: CallActions;
  graphActions: {
    onRestartWorkflowFromNode: (node: { execution_id: string; reasoner_id: string }) => void;
    onRerunNodeOnly: (node: { execution_id: string; reasoner_id: string }) => void;
    onForkFromNode: (executionId: string) => void;
  };
  searchRef: RefObject<HTMLInputElement | null>;
  /** Calls the access layer refused or held, by the call that made them. */
  refusals: RefusalIndex | null;
  /** The call whose error the run's error block already shows in full. */
  errorAboveId: string | null;
  onShowError: () => void;
}) {
  // The view lives in the URL (?view=logs), so a link or a reload lands on the same tab.
  const [params, setParams] = useSearchParams();
  const view: CallsView = (["reasoners", "graph", "logs"] as const).find((v) => v === params.get("view")) ?? "timeline";
  const setView = useCallback(
    (v: CallsView) =>
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (v === "timeline") next.delete("view");
          else next.set("view", v);
          return next;
        },
        { replace: true },
      ),
    [setParams],
  );
  const [folds, setFolds] = useState<FoldState>(() => defaultFolds(model));
  const [compress, setCompress] = useState(true);
  const [window_, setWindow] = useState<[number, number]>([0, 1]);
  const [showCritical, setShowCritical] = useState(false);
  const [query, setQuery] = useState("");
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [focusAgent, setFocusAgent] = useState<string | null>(null);

  // A new run (or a refetch that changed its root) starts from its own defaults.
  const rootId = model.root.id;
  const lastRoot = useRef(rootId);
  useEffect(() => {
    if (lastRoot.current === rootId) return;
    lastRoot.current = rootId;
    setFolds(defaultFolds(model));
    setWindow([0, 1]);
  }, [rootId, model]);

  // Whatever selected a call, its row is visible.
  useEffect(() => {
    if (selectedId && model.byId.has(selectedId)) setFolds((f) => reveal(model, selectedId, f));
  }, [model, selectedId]);

  const axis = useMemo(() => buildAxis(model, compress), [model, compress]);
  const canCompress = useMemo(() => buildAxis(model, true).compressed, [model]);
  useEffect(() => setWindow([0, 1]), [compress]);

  const match = useMemo(() => searchCalls(model, query), [model, query]);
  const rows = useMemo(() => flattenRows(model, folds, match, refusals), [model, folds, match, refusals]);
  const critical = useMemo(() => (showCritical ? criticalPath(model) : null), [model, showCritical]);
  const rootTerminal = TERMINAL.has(normalizeExecutionStatus(model.root.step.status));

  const toggleCall = useCallback((id: string) => {
    setFolds((f) => {
      const folded = new Set(f.folded);
      if (folded.has(id)) folded.delete(id);
      else folded.add(id);
      return { ...f, folded };
    });
  }, []);
  const toggleGroup = useCallback((id: string) => {
    setFolds((f) => {
      const openGroups = new Set(f.openGroups);
      if (openGroups.has(id)) openGroups.delete(id);
      else openGroups.add(id);
      return { ...f, openGroups };
    });
  }, []);

  const failureIndex = selectedId ? model.failures.findIndex((n) => n.id === selectedId) : -1;
  const stepFailure = useCallback(
    (dir: 1 | -1) => {
      const list = model.failures;
      if (!list.length) return;
      const at = selectedId ? list.findIndex((n) => n.id === selectedId) : -1;
      const next = at < 0 ? (dir > 0 ? 0 : list.length - 1) : (at + dir + list.length) % list.length;
      onSelect(list[next].id);
    },
    [model.failures, onSelect, selectedId],
  );

  const selected = selectedId ? model.byId.get(selectedId) : undefined;
  const zoomed = window_[1] - window_[0] < 0.999;
  const failedCount = model.failures.length;
  const timedOutOnly = failedCount > 0 && model.failures.every((n) => n.status === "timeout");

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 lg:flex-row lg:items-stretch">
      <section aria-label="Calls" className="flex min-h-0 min-w-0 flex-1 flex-col lg:basis-[62%]" style={{ "--tree": `${treeWidthPx(model)}px` } as CSSProperties}>
        {/* One toolbar row: what the left side shows. */}
        <div className="mb-2 flex min-w-0 shrink-0 flex-wrap items-center gap-2">
          <Tabs value={view} onValueChange={(v) => setView(v as CallsView)}>
            <TabsList variant="segmented" density="cosy" className="h-8 p-0.5" aria-label="Show the calls as">
              <TabsTrigger value="timeline" variant="segmented" size="sm" className="px-3">
                Timeline
              </TabsTrigger>
              {model.size > 1 ? (
                <TabsTrigger value="reasoners" variant="segmented" size="sm" className="px-3">
                  Reasoners
                </TabsTrigger>
              ) : null}
              <TabsTrigger value="graph" variant="segmented" size="sm" className="px-3">
                Graph
              </TabsTrigger>
              <TabsTrigger value="logs" variant="segmented" size="sm" className="px-3">
                Logs
              </TabsTrigger>
            </TabsList>
          </Tabs>
          {/* Search filters the call tree and the graph, so it lives with them. */}
          {view === "timeline" || view === "graph" ? (
            <>
              <label className="relative flex h-8 w-[9.5rem] min-w-[7rem] shrink items-center">
                <Search className="pointer-events-none absolute left-2.5 size-3.5 text-muted-foreground" aria-hidden />
                <input
                  ref={searchRef}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Escape") setQuery("");
                  }}
                  placeholder="Find a call"
                  aria-label="Find a call by reasoner, agent node or status"
                  aria-keyshortcuts="/"
                  className="h-8 w-full rounded-full bg-field pl-8 pr-7 text-body text-foreground outline-none placeholder:text-muted-foreground"
                />
                {query ? (
                  <button type="button" aria-label="Clear the search" onClick={() => setQuery("")} className="absolute right-1.5 grid size-5 place-items-center rounded-full text-muted-foreground hover:bg-press">
                    <X className="size-3" aria-hidden />
                  </button>
                ) : null}
              </label>
              {/* Always mounted, so screen readers announce each new count as the search changes. */}
              <span className="af-figure text-meta text-muted-foreground empty:hidden" role="status">
                {match ? `${match.size} of ${model.size}` : ""}
              </span>
            </>
          ) : null}
          <AgentNodes model={model} onFocus={setFocusAgent} onPick={(a) => setQuery(a)} />
          <span className="flex-1" />
          {/* One failure needs no stepper: the cause line above already goes to it. */}
          {failedCount > 1 ? (
            <span className="flex items-center" role="group" aria-label={timedOutOnly ? "Timed-out calls" : "Failed calls"}>
              <span className={cn("af-figure px-1 text-meta", timedOutOnly ? "text-status-warning" : "text-status-error")}>
                {failureIndex >= 0 ? `${failureIndex + 1} of ${failedCount}` : failedCount} {timedOutOnly ? "timed out" : "failed"}
              </span>
              <button type="button" className="af-icon-btn size-7" aria-label="Previous failure (Shift+E)" title="Previous failure (Shift+E)" onClick={() => stepFailure(-1)}>
                <ChevronUp className="size-4" aria-hidden />
              </button>
              <button type="button" className="af-icon-btn size-7" aria-label="Next failure (E)" title="Next failure (E)" onClick={() => stepFailure(1)}>
                <ChevronDown className="size-4" aria-hidden />
              </button>
            </span>
          ) : null}
          {(view === "timeline" || view === "graph") && model.size > 1 ? (
            <button
              type="button"
              className={cn("af-btn", showCritical && "bg-press")}
              data-size="sm"
              aria-pressed={showCritical}
              title="Mark the calls the run waited on, end to end"
              onClick={() => setShowCritical((v) => !v)}
            >
              Critical path
            </button>
          ) : null}
        </div>

        {view === "logs" ? (
          <RunLogView
            runId={dag.root_workflow_id}
            model={model}
            live={!rootTerminal}
            selectedId={selectedId}
            onSelect={onSelect}
            onShowInTimeline={(id) => {
              onSelect(id);
              setView("timeline");
            }}
          />
        ) : view === "graph" ? (
          <div className="flex min-h-[22rem] min-w-0 flex-1 flex-col">
            <ErrorBoundary>
              <RunFlowGraph model={model} selectedId={selectedId} onSelect={onSelect} critical={critical} match={match} focusAgent={focusAgent} />
            </ErrorBoundary>
          </div>
        ) : view === "reasoners" ? (
          <ReasonerTable model={model} selectedId={selectedId} onSelect={onSelect} />
        ) : (
          <>
            {/* The time window: the whole run, aligned with the plot below it. */}
            {model.size >= MINIMAP_MIN_CALLS || canCompress ? (
              <div className="mb-1 grid shrink-0 grid-cols-[minmax(15rem,min(var(--tree),46%))_minmax(0,1fr)_5.5rem] items-center">
                <span className="af-figure flex min-w-0 items-center gap-1.5 px-2 text-meta text-muted-foreground">
                  {zoomed ? (
                    <>
                      <span className="truncate">
                        +{formatOffset(axis.t(window_[0]) - model.startMs)} to +{formatOffset(axis.t(window_[1]) - model.startMs)}
                      </span>
                      <button type="button" className="af-btn" data-size="sm" onClick={() => setWindow([0, 1])}>
                        Whole run
                      </button>
                    </>
                  ) : (
                    <>
                      <span className="truncate">{axis.compressed ? `${formatOffset(axis.hiddenMs)} idle folded` : "Drag to zoom"}</span>
                      {/* Folding idle time belongs with the time window it changes. */}
                      {canCompress ? (
                        <button
                          type="button"
                          className="af-btn shrink-0"
                          data-size="sm"
                          aria-pressed={!compress}
                          title={compress ? "Show idle time to scale" : "Fold long idle stretches"}
                          onClick={() => setCompress((v) => !v)}
                        >
                          {compress ? "Show" : "Fold idle"}
                        </button>
                      ) : null}
                    </>
                  )}
                </span>
                <TraceMinimap model={model} axis={axis} view={window_} onView={setWindow} selectedId={selectedId} hoveredId={hoveredId} />
                <span />
              </div>
            ) : null}
            {match && match.size === 0 ? (
              <div className="flex flex-col items-start gap-2 px-2 py-6">
                <p className="m-0 text-body text-muted-foreground">No call matches “{query}”. Search covers reasoner names, agent nodes, statuses and call IDs.</p>
                <button type="button" className="af-btn" data-variant="quiet" data-size="sm" onClick={() => setQuery("")}>
                  Clear the search
                </button>
              </div>
            ) : (
              // Sized to its rows, so a short run leaves room for the breakdown below; a long one still scrolls.
              <div className="min-h-0 min-w-0" style={{ flex: `0 1 ${28 + rows.length * ROW_PX + 8}px` }}>
                <TraceWaterfall
                  model={model}
                  axis={axis}
                  rows={rows}
                  view={window_}
                  selectedId={selectedId}
                  hoveredId={hoveredId}
                  critical={critical}
                  match={match}
                  focusAgent={focusAgent}
                  rootTerminal={rootTerminal}
                  onSelect={onSelect}
                  onHover={setHoveredId}
                  onToggleCall={toggleCall}
                  onToggleGroup={toggleGroup}
                  onNextFailure={stepFailure}
                  onFocusSearch={() => searchRef.current?.focus()}
                  refusals={refusals}
                />
              </div>
            )}
            {model.agents.length > 0 ? <AgentBreakdown model={model} onPick={(a) => setQuery(a)} onFocus={setFocusAgent} /> : null}
          </>
        )}
      </section>

      <aside aria-label="Selected call" className="af-rail flex min-h-0 min-w-0 flex-col overflow-hidden !p-0 lg:max-w-[38rem] lg:basis-[38%]">
        {selected ? (
          <CallDetail
            key={selected.id}
            model={model}
            node={selected}
            relatedNodeIds={relatedNodeIds}
            onSelect={onSelect}
            actions={actions}
            refusals={refusals?.get(selected.id) ?? null}
            errorAbove={selected.id === errorAboveId}
            onShowError={onShowError}
          />
        ) : (
          <p className="m-auto p-6 text-body text-muted-foreground">Pick a call to see what went in and what came out.</p>
        )}
      </aside>
    </div>
  );
}

/** The run's agent nodes: their line colour, how many calls each took, and a way to find them. */
function AgentNodes({ model, onFocus, onPick }: { model: TraceModel; onFocus: (agent: string | null) => void; onPick: (agent: string) => void }) {
  const counts = useMemo(() => {
    const m = new Map<string, { calls: number; failed: number }>();
    for (const n of model.byId.values()) {
      const c = m.get(n.step.agent_node_id) ?? { calls: 0, failed: 0 };
      c.calls += 1;
      if (BAD.has(n.status)) c.failed += 1;
      m.set(n.step.agent_node_id, c);
    }
    return m;
  }, [model]);
  return (
    <Popover onOpenChange={(open) => !open && onFocus(null)}>
      <PopoverTrigger asChild>
        <button type="button" className="af-btn" data-size="sm">
          <span className="flex -space-x-1" aria-hidden>
            {model.agents.slice(0, AGENT_HUES).map((a) => (
              <NodeAvatar key={a} id={a} size="xs" className="rounded-[6px] ring-2 ring-background" />
            ))}
          </span>
          <span className="af-figure">{model.agents.length}</span> {model.agents.length === 1 ? "agent node" : "agent nodes"}
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-72 p-1.5" onPointerLeave={() => onFocus(null)}>
        <ul className="m-0 flex list-none flex-col p-0">
          {model.agents.map((a) => {
            const c = counts.get(a)!;
            return (
              <li key={a}>
                <button
                  type="button"
                  className="af-row w-full text-left"
                  onPointerEnter={() => onFocus(a)}
                  onFocus={() => onFocus(a)}
                  onClick={() => onPick(a)}
                  title={`Find ${a}'s calls`}
                >
                  <NodeAvatar id={a} size="xs" />
                  <span className="af-row-title">{a}</span>
                  <span className="af-row-end">
                    {c.calls}
                    {c.failed ? <span className="text-status-error"> · {c.failed} failed</span> : null}
                  </span>
                  <span />
                </button>
              </li>
            );
          })}
        </ul>
      </PopoverContent>
    </Popover>
  );
}
