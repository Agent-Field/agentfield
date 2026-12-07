import type { ReactNode } from "react";
import { Link } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { ArrowDownLeft, ArrowUpRight, Code2, Server, TriangleAlert } from "lucide-react";
import { cn } from "@/lib/utils";
import { Hint, Section, SkelRows } from "@/components/kit/Kit";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import { StatusMark } from "@/components/kit/StatusMark";
import { blockedRunTitle, isSucceededWithBlocks, runDisplayStatus } from "@/utils/status";
import { formatDuration } from "@/utils/duration";
import { fetchRunLogPage } from "@/services/runLogApi";
import { DEFAULT_QUERY } from "@/pages/runLog/runLogQuery";
import { getNodePeers, getNodeVersions, type NodePeer } from "@/services/nodeProfileApi";
import type { AgentNode, AgentNodeSummary } from "@/types/agentfield";
import type { DevWindow } from "@/services/dashboardService";
import { ago, failRate, runsLink, utcDay, utcMoment } from "@/pages/dashboard/devDashboard";
import type { NodeHealth } from "@/utils/nodeHealth";
import { beatAge, runtimeText } from "./nodeModel";
import { nodeHref } from "./NodeList";

/*
 * The node page's lower sections, each a small table: who calls it and whom it calls, its newest runs, its health
 * and registrations, and its runtime config marked by where each value comes from (code or control plane).
 */

// ── Calls ─────────────────────────────────────────────────────────────────────────────────────────

function PeerList({ icon: Icon, label, peers, window }: { icon: typeof ArrowUpRight; label: string; peers: NodePeer[]; window: DevWindow }) {
  return (
    <div className="flex min-w-0 flex-col">
      <span className="flex items-center gap-1.5 px-2 text-meta text-muted-foreground">
        <Icon aria-hidden className="size-3.5" />
        {label}
      </span>
      {peers.length === 0 ? (
        <span className="px-2 py-1 text-meta text-muted-foreground">None</span>
      ) : (
        <ul className="m-0 flex list-none flex-col p-0">
          {peers.slice(0, 6).map((p) => (
            <li key={p.node}>
              <Link to={nodeHref(p.node, window)} className="grid grid-cols-[minmax(0,1fr)_3.5rem_3rem] items-center gap-x-2 rounded-md px-2 py-0.5 hover:bg-well">
                <span className="flex min-w-0 items-center gap-2" translate="no">
                  <NodeAvatar id={p.node} size="xs" />
                  <span className="truncate text-body">{p.node}</span>
                </span>
                <span className="af-figure text-right text-meta">{p.calls.toLocaleString()}</span>
                <span className={cn("af-figure text-right text-meta", p.failed ? "text-status-error" : "text-muted-foreground")}>{failRate(p.failed, p.calls)}</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function NodeCalls({ nodeId, from, to, window }: { nodeId: string; from?: string; to?: string; window: DevWindow }) {
  const q = useQuery({
    queryKey: ["node-peers", nodeId, from, to],
    queryFn: ({ signal }) => getNodePeers(nodeId, from!, to!, signal),
    enabled: !!from && !!to,
    staleTime: 60_000,
    retry: false,
  });
  return (
    <Section title="Calls" actions={<Hint label="About calls">Cross-node calls in window. Calls · error %.</Hint>}>
      {q.isLoading || !from ? (
        <SkelRows count={3} label="Loading calls" />
      ) : q.isError ? (
        <p className="m-0 px-2 text-meta text-muted-foreground" title={(q.error as Error).message}>
          Calls unavailable
        </p>
      ) : (
        <div className="flex flex-col gap-2">
          <PeerList icon={ArrowDownLeft} label="Called by" peers={q.data?.callers ?? []} window={window} />
          <PeerList icon={ArrowUpRight} label="Calls" peers={q.data?.callees ?? []} window={window} />
        </div>
      )}
    </Section>
  );
}

// ── Recent runs ───────────────────────────────────────────────────────────────────────────────────

export function NodeRuns({ nodeId, from, to, window }: { nodeId: string; from?: string; to?: string; window: DevWindow }) {
  const q = useQuery({
    queryKey: ["node-runs", nodeId, from, to],
    queryFn: ({ signal }) => fetchRunLogPage({ ...DEFAULT_QUERY, range: "custom", agent: [nodeId] }, { from: new Date(from!), to: new Date(to!) }, undefined, 8, signal),
    enabled: !!from && !!to,
    staleTime: 30_000,
    retry: false,
  });
  const runs = q.data?.runs ?? [];
  return (
    <Section title="Recent runs" to={runsLink(window, { agent: nodeId })} toLabel="Runs">
      {q.isLoading || !from ? (
        <SkelRows count={4} label="Loading runs" />
      ) : q.isError ? (
        <p className="m-0 px-2 text-meta text-muted-foreground" title={(q.error as Error).message}>
          Runs unavailable
        </p>
      ) : runs.length === 0 ? (
        <p className="m-0 px-2 text-meta text-muted-foreground">No runs started here</p>
      ) : (
        <ul className="m-0 flex list-none flex-col p-0">
          {runs.map((r) => (
            <li key={r.run_id}>
              <Link to={`/runs/${encodeURIComponent(r.run_id)}`} className="grid grid-cols-[1rem_minmax(0,1fr)_3.5rem_3.5rem] items-center gap-x-2 rounded-md px-2 py-0.5 hover:bg-well" title={r.error || (isSucceededWithBlocks(runDisplayStatus(r)) ? blockedRunTitle(r.blocked_calls ?? 0) : r.run_id)}>
                <StatusMark status={runDisplayStatus(r)} still />
                <span className="truncate text-body" translate="no">
                  {r.reasoner}
                </span>
                <span className="af-figure text-right text-meta text-muted-foreground">{r.duration_ms !== undefined ? formatDuration(r.duration_ms) : ""}</span>
                <span className="af-figure text-right text-meta text-muted-foreground" title={utcMoment(r.started_at)}>
                  {ago((Date.now() - Date.parse(r.started_at)) / 1000)}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

// ── Health and deploys ────────────────────────────────────────────────────────────────────────────

function Fact({ label, children, title }: { label: ReactNode; children: ReactNode; title?: string }) {
  return (
    <div className="grid grid-cols-[6.5rem_minmax(0,1fr)] items-baseline gap-x-2 px-2 py-0.5 text-meta" title={title}>
      <span className="text-muted-foreground">{label}</span>
      <span className="min-w-0 truncate text-foreground">{children}</span>
    </div>
  );
}

export function NodeHealthBlock({ node, details, health, now }: { node: AgentNodeSummary; details?: AgentNode; health: NodeHealth; now: number }) {
  const versions = useQuery({ queryKey: ["node-versions", node.id], queryFn: ({ signal }) => getNodeVersions(node.id, signal), staleTime: 60_000, retry: false });
  const beat = beatAge(node, now);
  const interval = (details as { communication_config?: { heartbeat_interval?: string } } | undefined)?.communication_config?.heartbeat_interval;
  return (
    <Section
      title="Health"
      actions={
        <span className="flex items-center gap-1 text-meta text-status-warning" title="Several control planes share this database. Each writes node state from its own checks, so state can flip between them.">
          <TriangleAlert aria-hidden className="size-3.5" />
          Shared DB
        </span>
      }
    >
      <Fact label="State">
        <StatusChip health={health} quiet={health.key === "ready"} />
      </Fact>
      <Fact label="Heartbeat" title={node.last_heartbeat ? utcMoment(node.last_heartbeat) : undefined}>
        <span className="af-figure">{beat === null ? "Never" : beat < 60_000 ? `${Math.max(1, Math.round(beat / 1000))}s ago` : `${ago(beat / 1000)} ago`}</span>
        {interval ? <span className="text-muted-foreground"> · every {interval}</span> : null}
      </Fact>
      <Fact label="Health check">{node.health_status || "—"}</Fact>
      <Fact label="Lifecycle">{String(node.lifecycle_status || "—").replace(/_/g, " ")}</Fact>
      <span className="mt-1 px-2 text-meta text-muted-foreground">Registrations</span>
      {versions.isLoading ? (
        <SkelRows count={1} label="Loading registrations" />
      ) : (
        <ul className="m-0 flex list-none flex-col p-0">
          {(versions.data?.versions ?? []).map((v, i) => (
            <li key={`${v.version}-${v.registered_at}`} className="grid grid-cols-[4rem_minmax(0,1fr)_auto] items-baseline gap-x-2 px-2 py-0.5 text-meta" title={`Registered ${utcMoment(v.registered_at)}${v.instance_id ? ` · instance ${v.instance_id}` : ""}`}>
              <span className="af-figure font-medium text-foreground">v{v.version.replace(/^v/, "") || "?"}</span>
              <span className="af-figure text-muted-foreground">
                {utcDay(v.registered_at)} · {v.reasoners + v.skills} endpoints
              </span>
              <span className="text-muted-foreground">{i === 0 ? "current" : ""}</span>
            </li>
          ))}
        </ul>
      )}
    </Section>
  );
}

// ── Config ────────────────────────────────────────────────────────────────────────────────────────

type Meta = {
  deployment?: { environment?: string; platform?: string; region?: string; tags?: { sdk_version?: string; language?: string } };
};

function Source({ cp }: { cp?: boolean }) {
  const Icon = cp ? Server : Code2;
  return <Icon aria-label={cp ? "Set by the control plane" : "Set in code"} className="size-3 shrink-0 text-muted-foreground" />;
}

function ConfigRow({ label, value, cp, mono, title }: { label: string; value?: ReactNode; cp?: boolean; mono?: boolean; title?: string }) {
  if (value === undefined || value === null || value === "") return null;
  return (
    <div className="grid grid-cols-[0.75rem_6.5rem_minmax(0,1fr)] items-baseline gap-x-2 px-2 py-0.5 text-meta" title={title}>
      <Source cp={cp} />
      <span className="text-muted-foreground">{label}</span>
      <span className={cn("min-w-0 truncate text-foreground", mono && "font-mono")}>{value}</span>
    </div>
  );
}

export function NodeConfig({ node, details }: { node: AgentNodeSummary; details?: AgentNode }) {
  const d = details as (AgentNode & { metadata?: Meta; communication_config?: { protocols?: string[] }; traffic_weight?: number; group_id?: string; instance_id?: string }) | undefined;
  const dep = d?.metadata?.deployment;
  return (
    <Section
      title="Config"
      actions={
        <Hint label="About config">
          Code: sent at registration. Control plane: set here. Weights aren&apos;t used for routing yet.
        </Hint>
      }
    >
      <ConfigRow label="Runtime" value={runtimeText(dep)} />
      <ConfigRow label="Environment" value={[dep?.environment, dep?.region].filter(Boolean).join(" · ")} />
      <ConfigRow label="Protocols" value={d?.communication_config?.protocols?.join(", ")} />
      <ConfigRow label="Deployment" value={node.deployment_type === "serverless" ? "Serverless" : node.deployment_type ? "Long-running" : undefined} />
      <ConfigRow label="Group" value={d?.group_id && d.group_id !== node.id ? d.group_id : undefined} mono />
      <ConfigRow label="Instance" value={d?.instance_id ? d.instance_id.slice(0, 12) : undefined} mono title={d?.instance_id} />
      <ConfigRow label="Team" value={node.team_id} cp />
      <ConfigRow label="Weight" value={d?.traffic_weight !== undefined ? `${d.traffic_weight} · not routed` : undefined} cp title="Routing ignores weights. Re-registering resets it." />
      {node.deployment_type === "serverless" ? <ConfigRow label="Inbound auth" value={node.origin_auth_required ? "Required" : "Not required"} /> : null}
    </Section>
  );
}

export function DeployedAgo({ at, now }: { at?: string; now: number }) {
  if (!at) return null;
  return <span title={utcMoment(at)}>deployed {ago((now - Date.parse(at)) / 1000)} ago</span>;
}
