import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Search, X } from "lucide-react";
import { useAgents, useAgentTagSummaries } from "@/hooks/queries";
import { EmptyState, ErrorState, PageHeader, SkelRows } from "@/components/kit/Kit";
import { Input } from "@/components/ui/input";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { cn } from "@/lib/utils";
import type { DevWindow } from "@/services/dashboardService";
import { getNodeLoad } from "@/services/nodeProfileApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import { nodeHealth } from "@/utils/nodeHealth";
import { isDevWindow, WINDOWS } from "@/pages/dashboard/devDashboard";
import { NodeList } from "./agentNodes/NodeList";
import { NodePreview } from "./agentNodes/NodePreview";
import { NodeDetail } from "./agentNodes/NodeDetail";
import { byImpact, isDown, isFailing, isIdle, matchesNode, showFilter, type ListNode, type NodeShow } from "./agentNodes/nodeModel";

/*
 * Agent nodes, for builders running them as APIs: one dense row per node, failing first, filters in one bar, a
 * preview beside the list, and the node's own page (?node=) for everything else. The window (?window=) is shared by
 * the list, the preview and the page.
 */

function useNow(ms: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = globalThis.setInterval(() => setNow(Date.now()), ms);
    return () => globalThis.clearInterval(t);
  }, [ms]);
  return now;
}

const SHOWS: { key: NodeShow; label: string; test: (n: ListNode) => boolean }[] = [
  { key: "failing", label: "Failing", test: isFailing },
  { key: "down", label: "Not ready", test: isDown },
  { key: "idle", label: "Idle", test: isIdle },
];

export function AgentsPage() {
  const { data, isLoading, isError, error } = useAgents({ refetchInterval: 15_000 });
  const { data: tagAgents } = useAgentTagSummaries();
  const now = useNow(15_000);
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();

  const openId = params.get("node");
  const peek = params.get("peek");
  const rawWindow = params.get("window");
  const window: DevWindow = isDevWindow(rawWindow) ? rawWindow : "24h";
  const show = (params.get("show") as NodeShow | null) ?? "all";
  const [query, setQuery] = useState(params.get("q") ?? "");

  const set = (patch: Record<string, string | null>, replace = true) =>
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        for (const [k, v] of Object.entries(patch)) {
          if (v) next.set(k, v);
          else next.delete(k);
        }
        return next;
      },
      { replace },
    );
  useEffect(() => {
    const t = globalThis.setTimeout(() => {
      if ((params.get("q") ?? "") !== query) set({ q: query || null });
    }, 250);
    return () => globalThis.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query]);

  const load = useQuery({
    queryKey: ["node-load", window],
    queryFn: ({ signal }) => getNodeLoad(window, signal),
    refetchInterval: 30_000,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const tagsById = useMemo(() => {
    const m = new Map<string, AgentTagSummary>();
    for (const a of tagAgents ?? []) m.set(a.agent_id, a);
    return m;
  }, [tagAgents]);

  const nodes = useMemo(() => data?.nodes ?? [], [data?.nodes]);
  const rows: ListNode[] = useMemo(() => {
    const byNode = new Map((load.data?.nodes ?? []).map((l) => [l.node, l]));
    return nodes
      .map((node) => ({ node, health: nodeHealth(node, now), load: byNode.get(node.id), registeredAt: load.data?.registered?.[node.id] }))
      .sort(byImpact);
  }, [nodes, load.data, now]);
  const minutes = load.data ? (Date.parse(load.data.to) - Date.parse(load.data.from)) / 60_000 : 24 * 60;

  const openNode = nodes.find((n) => n.id === openId) ?? null;
  if (openNode) {
    return (
      <NodeDetail
        key={openNode.id}
        node={openNode}
        health={nodeHealth(openNode, now)}
        tagSummary={tagsById.get(openNode.id)}
        window={isDevWindow(rawWindow) ? rawWindow : undefined}
        onWindow={(w) => set({ window: w })}
        now={now}
        onClose={() => {
          // Back to the list when the list opened it; a linked node goes to the list.
          if (((globalThis.history.state as { idx?: number } | null)?.idx ?? 0) > 0) {
            navigate(-1);
            return;
          }
          set({ node: null }, false);
        }}
      />
    );
  }

  const shown = rows.filter(showFilter(show)).filter((r) => matchesNode(r, query));
  const peekRow = rows.find((r) => r.node.id === peek) ?? null;
  const ready = rows.filter((r) => r.health.key === "ready").length;
  const loaded = !isLoading && !isError && nodes.length > 0;
  const unknownNode = openId && !isLoading && !openNode;

  return (
    <div className="mx-auto flex min-h-0 w-full max-w-6xl flex-1 flex-col gap-3">
      <PageHeader
        title="Agent nodes"
        meta={loaded ? [<span key="r" className="af-figure">{ready} of {nodes.length} ready</span>] : []}
        actions={
          <>
            <button type="button" className="af-btn" data-size="sm" onClick={() => navigate(`/agents/map?window=${window}`)} title="Who calls whom across the fleet">
              Map
            </button>
            <SegmentedControl size="sm" value={window} onValueChange={(w) => set({ window: w })} options={WINDOWS.map((w) => ({ value: w.value, label: w.label }))} />
          </>
        }
      />
      {unknownNode ? (
        <p role="status" className="m-0 flex items-center gap-2 px-2 text-body">
          <span className="font-mono">{openId}</span>
          <span className="text-muted-foreground">not registered</span>
          <button type="button" className="af-btn" data-size="sm" onClick={() => set({ node: null })} aria-label="Dismiss">
            <X aria-hidden />
          </button>
        </p>
      ) : null}

      {loaded ? (
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="relative min-w-0 flex-1 sm:max-w-sm">
            <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Filter by name, version, URL" className="h-8 pl-8" aria-label="Filter agent nodes" />
          </div>
          <div role="group" aria-label="Show" className="flex items-center gap-0.5">
            {SHOWS.map((s) => {
              const count = rows.filter(s.test).length;
              const on = show === s.key;
              return (
                <button key={s.key} type="button" aria-pressed={on} onClick={() => set({ show: on ? null : s.key })} className={cn("af-btn", on && "bg-press hover:bg-press")} data-size="sm">
                  {s.label}
                  <span className={cn("af-figure text-meta", count && s.key !== "idle" ? "text-status-error" : "text-muted-foreground")}>{count}</span>
                </button>
              );
            })}
          </div>
          {load.isError ? (
            <span className="text-meta text-muted-foreground" title={(load.error as Error).message}>
              Load unavailable
            </span>
          ) : null}
        </div>
      ) : null}

      {isError ? <ErrorState title="Couldn't load agent nodes" reason={error instanceof Error ? error.message : undefined} /> : null}
      {isLoading ? <SkelRows count={6} label="Loading agent nodes" /> : null}
      {!isLoading && !isError && nodes.length === 0 ? (
        <EmptyState title="No agent nodes yet">
          Run <code className="rounded bg-field px-1 font-mono">af run</code> in an agent&apos;s folder.
        </EmptyState>
      ) : null}
      {loaded && shown.length === 0 ? (
        <EmptyState
          title="No nodes match"
          action={
            <button
              type="button"
              className="af-btn"
              data-variant="quiet"
              onClick={() => {
                setQuery("");
                set({ q: null, show: null });
              }}
            >
              Clear filters
            </button>
          }
        />
      ) : null}

      {loaded && shown.length ? (
        <div className="flex min-h-0 min-w-0 flex-1 gap-3">
          <div className="min-w-0 flex-1">
            <NodeList
              rows={shown}
              minutes={minutes}
              window={window}
              peek={peekRow?.node.id ?? null}
              onPeek={(id) => set({ peek: id })}
              loadReady={!!load.data}
              now={now}
            />
          </div>
          {peekRow ? (
            <div className="sticky top-2 max-h-[calc(100vh-6rem)] w-[40%] min-w-[22rem] shrink-0 overflow-hidden rounded-panel bg-well">
              <NodePreview r={peekRow} window={window} minutes={minutes} now={now} onClose={() => set({ peek: null })} />
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

