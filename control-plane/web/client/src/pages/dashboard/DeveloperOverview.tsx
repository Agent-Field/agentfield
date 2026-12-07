import { useMemo } from "react";
import { Link, useSearchParams } from "react-router";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, CircleSlash, TrendingUp, type LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { useAgents, useLLMHealth, useQueueStatus } from "@/hooks/queries";
import { getDeveloperDashboard, getFailureGroups, getTriggerMetrics, type DevDashboard, type DevWindow } from "@/services/dashboardService";
import { ErrorState, PageHeader, Skel } from "@/components/kit/Kit";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import type { StatusTone } from "@/components/kit/StatusMark";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { SegmentedControl } from "@/components/ui/segmented-control";
import type { AgentNodeSummary } from "@/types/agentfield";
import { healthOf, nodeHealth, type NodeHealthKey } from "@/utils/nodeHealth";
import { SignalCharts } from "@/components/kit/SignalCharts";
import { EndpointTable } from "./EndpointTable";
import { ERROR_BARS, ErrorGroups } from "@/components/kit/ErrorGroups";
import { NodeGrid, type GridNode } from "./NodeGrid";
import { ago, FAILING, groupTrend, isDevWindow, runsLink, stallSentence, utcMoment, WINDOWS } from "./devDashboard";

/*
 * The Developer dashboard, read like an APM overview of reasoners as services: what needs you (at most two lines),
 * the golden signals on one time axis, reasoners as endpoints, error groups, and agent nodes as infrastructure.
 * Counts and latency come from the run-log rollups (GET /dashboard/developer), errors from /run-log/failures, and
 * readiness from the node-health model the header uses. Words live in tooltips; the page shows figures.
 */

function useScope() {
  const [params, setParams] = useSearchParams();
  const raw = params.get("window");
  const list = (k: string) => (params.get(k) ?? "").split(",").filter(Boolean);
  const set = (k: string, v: string[] | string | undefined) =>
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev);
        const s = Array.isArray(v) ? v.join(",") : v;
        if (s) next.set(k, s);
        else next.delete(k);
        return next;
      },
      { replace: true },
    );
  return { window: isDevWindow(raw) ? raw : undefined, agents: list("agent"), tags: list("tag"), focus: params.get("focus") ?? undefined, set };
}

type Scope = ReturnType<typeof useScope>;

function useDashboard(scope: Scope) {
  const dash = useQuery({
    queryKey: ["dev-dashboard", scope.window ?? "auto", scope.agents.join(","), scope.tags.join(","), scope.focus ?? ""],
    queryFn: () => getDeveloperDashboard(scope),
    refetchInterval: 30_000,
    placeholderData: keepPreviousData,
  });
  const d = dash.data;
  const errors = useQuery({
    queryKey: ["dev-errors", d?.from, d?.to, scope.agents.join(",")],
    queryFn: ({ signal }) => getFailureGroups({ from: d!.from, to: d!.to, agents: scope.agents, bars: ERROR_BARS }, signal),
    enabled: Boolean(d),
    refetchInterval: 60_000,
    placeholderData: keepPreviousData,
  });
  const agents = useAgents({ refetchInterval: 15_000 });
  const triggers = useQuery({ queryKey: ["trigger-metrics"], queryFn: getTriggerMetrics, refetchInterval: 60_000 });
  return { dash, errors, agents, triggers: triggers.data, llm: useLLMHealth().data, queue: useQueueStatus().data };
}

type Data = ReturnType<typeof useDashboard>;

// ─── Needs you: at most two chip lines ──────────────────────────────────────────────────────────────

type Need = {
  key: string;
  tone: StatusTone;
  icon?: LucideIcon;
  status?: string;
  health?: NodeHealthKey;
  chip: string;
  node?: string;
  name: string;
  fact?: string;
  title: string;
  to: string;
};

const NEEDS_SHOWN = 2;

function needs(data: Data, rows: GridNode[]): Need[] {
  const d = data.dash.data;
  const now = Date.now();
  const out: Need[] = [];
  const stalls = d?.stalls ?? [];
  if (stalls.length) {
    const s = stalls[0];
    out.push({
      key: "stopped",
      tone: "error",
      icon: CircleSlash,
      chip: "Runs stopped",
      node: s.agent,
      name: stalls.length > 1 ? `${s.reasoner} +${stalls.length - 1}` : s.reasoner,
      fact: `${ago(s.quiet_seconds)} · usually ${Math.round(s.usual_per_hour).toLocaleString()}/h`,
      title: stalls.map(stallSentence).join("\n"),
      to: runsLink("7d", { agent: s.agent, reasoner: s.reasoner }),
    });
  }
  const held = rows.filter((r) => r.health.key === "waiting");
  if (held.length) {
    out.push({
      key: "held",
      tone: "gold",
      health: "waiting",
      chip: "Needs approval",
      node: held[0].node.id,
      name: held.length > 1 ? `${held[0].node.id} +${held.length - 1}` : held[0].node.id,
      fact: "takes no calls",
      title: `${held.map((r) => r.node.id).join(", ")} wait for tag approval and take no calls.`,
      to: "/access",
    });
  }
  const trending = (data.errors.data?.groups ?? []).filter((g) => groupTrend(g, now));
  if (trending.length) {
    const g = trending[0];
    out.push({
      key: "errors",
      tone: "error",
      icon: TrendingUp,
      chip: groupTrend(g, now) === "new" ? "New error" : "Rising error",
      name: g.reasoners[0]?.value ?? "error",
      fact: `${g.last_24h.toLocaleString()} in 24 h`,
      title: g.example || g.cause,
      to: runsLink("24h", { status: FAILING.join(","), cause: g.id }),
    });
  }
  const down = rows.filter((r) => r.health.key !== "ready" && r.health.key !== "waiting");
  if (down.length) {
    const key = down[0].health.key;
    out.push({
      key: "down",
      tone: "error",
      health: key,
      chip: down.every((r) => r.health.key === key) ? healthOf(key).label : "Not ready",
      node: down[0].node.id,
      name: down.length > 1 ? `${down[0].node.id} +${down.length - 1}` : down[0].node.id,
      title: down.map((r) => `${r.node.id}: ${r.health.label}`).join("\n"),
      to: "/agents",
    });
  }
  const llmDown = data.llm?.enabled ? data.llm.endpoints.filter((e) => !e.healthy) : [];
  if (llmDown.length) out.push({ key: "llm", tone: "error", status: "failed", chip: "LLM down", name: llmDown.map((e) => e.name).join(", "), title: llmDown.map((e) => e.last_error || e.name).join("\n"), to: "/settings" });
  if (data.triggers && data.triggers.dlq_depth > 0)
    out.push({ key: "dlq", tone: "error", status: "failed", chip: "Dead letters", name: data.triggers.dlq_depth.toLocaleString(), title: "Inbound events not dispatched", to: "/triggers" });
  const full = data.queue?.enabled ? data.queue.agents.filter((a) => a.max > 0 && a.running >= a.max) : [];
  if (full.length) out.push({ key: "cap", tone: "warning", status: "waiting", chip: "At capacity", node: full[0].agent_node_id, name: full.map((a) => a.agent_node_id).join(", "), title: "New calls wait for a slot", to: "/agents" });
  if (data.agents.error && !data.agents.data) out.unshift({ key: "registry", tone: "neutral", status: "unknown", chip: "Not loaded", name: "Agent nodes", title: (data.agents.error as Error).message, to: "/agents" });
  return out;
}

function NeedsLine({ n }: { n: Need }) {
  return (
    <Link to={n.to} className="af-row" title={n.title}>
      <span className="flex w-4 justify-center">{n.node ? <NodeAvatar id={n.node} size="xs" health={n.health} /> : null}</span>
      <span className="af-row-title flex min-w-0 items-center gap-2">
        {n.health ? <StatusChip health={healthOf(n.health)} label={n.chip} /> : <StatusChip status={n.status} tone={n.tone} icon={n.icon} label={n.chip} />}
        <span className="truncate font-medium" translate="no">
          {n.name}
        </span>
        {n.fact ? <span className="af-figure truncate text-muted-foreground">{n.fact}</span> : null}
      </span>
      <span />
      <ChevronRight className="af-row-chevron" aria-hidden />
    </Link>
  );
}

function NeedsYou({ list }: { list: Need[] }) {
  if (list.length === 0) {
    return (
      <p className="m-0 flex items-center gap-2 px-2">
        <StatusChip tone="ok" status="succeeded" label="All clear" />
      </p>
    );
  }
  const more = list.slice(NEEDS_SHOWN);
  return (
    <section aria-label="Needs you" className="flex flex-col">
      {list.slice(0, NEEDS_SHOWN).map((n) => (
        <NeedsLine key={n.key} n={n} />
      ))}
      {more.length ? (
        <p className="af-meta px-2" title={more.map((n) => `${n.chip}: ${n.name}`).join("\n")}>
          +{more.length} more: {more.map((n) => n.chip.toLowerCase()).join(", ")}
        </p>
      ) : null}
    </section>
  );
}

// ─── Header controls ────────────────────────────────────────────────────────────────────────────────

function MultiPick({ label, all, values, options, onChange }: { label: string; all: string; values: string[]; options: string[]; onChange: (v: string[]) => void }) {
  const toggle = (v: string) => onChange(values.includes(v) ? values.filter((x) => x !== v) : [...values, v]);
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className={cn("h-8 gap-1 px-2.5 text-body", values.length > 0 && "bg-muted")}>
          {values.length === 0 ? all : values.length === 1 ? values[0] : `${label} · ${values.length}`}
          <ChevronDown className="size-3.5 text-muted-foreground" aria-hidden />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-64 p-1">
        {options.length === 0 ? (
          <p className="m-0 px-2 py-1.5 text-meta text-muted-foreground">None registered</p>
        ) : (
          <ul className="m-0 flex max-h-80 list-none flex-col overflow-y-auto overscroll-contain p-0">
            {values.length ? (
              <li>
                <button type="button" className="af-row w-full text-left" onClick={() => onChange([])}>
                  <span />
                  <span className="af-row-title text-muted-foreground">{all}</span>
                  <span />
                  <span />
                </button>
              </li>
            ) : null}
            {options.map((o) => (
              <li key={o}>
                <button type="button" className="af-row w-full text-left" aria-pressed={values.includes(o)} onClick={() => toggle(o)}>
                  <span className="flex w-4 justify-center">
                    <input type="checkbox" readOnly checked={values.includes(o)} tabIndex={-1} aria-hidden className="pointer-events-none" />
                  </span>
                  <span className="af-row-title" translate="no">
                    {o}
                  </span>
                  <span />
                  <span />
                </button>
              </li>
            ))}
          </ul>
        )}
      </PopoverContent>
    </Popover>
  );
}

function gridRows(nodes: AgentNodeSummary[], d: DevDashboard | undefined, data: Data): GridNode[] {
  const now = Date.now();
  const runs = new Map<string, number>();
  for (const r of d?.reasoners ?? []) runs.set(r.agent, (runs.get(r.agent) ?? 0) + r.runs);
  const reg = new Map((d?.nodes ?? []).map((n) => [n.id, n.registered_at]));
  const slots = new Map((data.queue?.enabled ? data.queue.agents : []).map((a) => [a.agent_node_id, { running: a.running, max: a.max }]));
  return nodes.map((node) => ({ node, health: nodeHealth(node, now), runs: runs.get(node.id) ?? 0, registeredAt: reg.get(node.id), slots: slots.get(node.id) }));
}

function freshness(d: DevDashboard, at: number) {
  const t = at ? new Date(at).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", timeZone: "UTC" }) : "";
  return (
    <span title={d.exact ? "Counts from the run-log rollup. Latency within ±12%." : "Estimated counts"}>
      {d.exact ? "Exact" : "≈"}
      {t ? ` · ${t} UTC` : ""}
      {d.totals.last_run_at ? ` · last run ${utcMoment(d.totals.last_run_at)}` : ""}
    </span>
  );
}

export function DeveloperOverview() {
  const scope = useScope();
  const data = useDashboard(scope);
  const d = data.dash.data;
  const nodes: AgentNodeSummary[] = useMemo(() => data.agents.data?.nodes ?? [], [data.agents.data]);
  const rows = useMemo(() => gridRows(nodes, d, data), [nodes, d, data]);
  const window: DevWindow = d?.window ?? scope.window ?? "24h";

  const controls = (
    <div className="flex flex-wrap items-center justify-end gap-1.5">
      <MultiPick label="Agent nodes" all="All agent nodes" values={scope.agents} options={nodes.map((n) => n.id).sort()} onChange={(v) => scope.set("agent", v)} />
      <MultiPick label="Tags" all="Any tag" values={scope.tags} options={d?.tags ?? []} onChange={(v) => scope.set("tag", v)} />
      <SegmentedControl size="sm" value={window} onValueChange={(v) => scope.set("window", v)} options={WINDOWS.map((w) => ({ value: w.value, label: w.label }))} />
    </div>
  );

  if (data.dash.error && !d) {
    return (
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-5">
        <PageHeader title="Dashboard" actions={controls} />
        <ErrorState title="Couldn't load run counts" reason={(data.dash.error as Error).message} onRetry={() => data.dash.refetch()} />
      </div>
    );
  }
  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-5" aria-busy={data.dash.isFetching || undefined}>
      <PageHeader title="Dashboard" meta={d ? [freshness(d, data.dash.dataUpdatedAt)] : []} actions={controls} />
      {!d ? (
        <>
          <Skel className="h-8 w-full" />
          <Skel className="h-64 w-full" />
          <Skel className="h-48 w-full" />
        </>
      ) : (
        <>
          <NeedsYou list={needs(data, rows)} />
          <SignalCharts d={d} runningNow={d.totals.running} />
          <EndpointTable d={d} focus={d.focus} onFocus={(v) => scope.set("focus", v)} />
          <ErrorGroups
              window={window}
              agents={scope.agents}
              groups={data.errors.data}
              loading={data.errors.isLoading}
            error={data.errors.data ? null : (data.errors.error as Error | null)}
          />
          <NodeGrid rows={rows} />
        </>
      )}
    </div>
  );
}
