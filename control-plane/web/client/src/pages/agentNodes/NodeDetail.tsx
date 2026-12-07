import { useMemo, useState } from "react";
import { Link } from "react-router";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ArrowLeft, KeyRound, RefreshCw } from "lucide-react";
import { cn } from "@/lib/utils";
import { ErrorState, Skel } from "@/components/kit/Kit";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import { identityStyle } from "@/components/kit/identity";
import { SignalCharts } from "@/components/kit/SignalCharts";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { useErrorNotification } from "@/components/ui/notification";
import { getNodeDetails } from "@/services/api";
import { startAgent } from "@/services/configurationApi";
import {
    getDeveloperDashboard,
    getFailureGroups,
    type DevDashboard,
    type DevWindow,
} from "@/services/dashboardService";
import { getNodeDID, getNodeVersions } from "@/services/nodeProfileApi";
import type { AgentNode, AgentNodeSummary } from "@/types/agentfield";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import { waitingTags, type NodeHealth } from "@/utils/nodeHealth";
import { ErrorGroups, ERROR_BARS } from "@/components/kit/ErrorGroups";
import { ago, utcMoment, WINDOWS } from "@/pages/dashboard/devDashboard";
import { beatAge, curlFor, runtimeText, sdkCallFor } from "./nodeModel";
import { NodeEndpoints } from "./NodeEndpoints";
import { CopyChip } from "./CopyChip";
import { NodeLogs, type LogRange } from "./NodeLogs";
import { NodeCalls, NodeConfig, NodeHealthBlock, NodeRuns } from "./NodeFacts";
import { NodeTraffic } from "./NodeTraffic";

/*
 * One agent node, read like an APM service page: who it is and how to call it (header, with copy), its golden
 * signals with deploy markers, its endpoints, its error groups, its logs (synced to the charts' window or a picked
 * bucket), then calls, recent runs, health and config. Words live in tooltips; the page shows figures.
 */

function useRestart(nodeId: string) {
    const [restarting, setRestarting] = useState(false);
    const showError = useErrorNotification();
    const restart = async () => {
        if (restarting) return;
        setRestarting(true);
        try {
            await startAgent(nodeId);
        } catch (err) {
            showError(
                `Couldn't restart ${nodeId}`,
                err instanceof Error ? err.message : undefined,
            );
        } finally {
            setRestarting(false);
        }
    };
    return { restarting, restart };
}

function shortDid(did: string): string {
    const tail = did.split(":").pop() ?? did;
    return tail.length > 14
        ? `${did.slice(0, did.length - tail.length)}${tail.slice(0, 6)}…${tail.slice(-4)}`
        : did;
}

/** Version registrations inside the window become deploy markers beside the dashboard's own. */
function withRegistrations(
    d: DevDashboard,
    versions: { version: string; registered_at: string }[] | undefined,
): DevDashboard {
    if (!versions?.length) return d;
    const from = Date.parse(d.from);
    const to = Date.parse(d.to);
    const extra = versions
        .filter((v) => {
            const t = Date.parse(v.registered_at);
            return (
                t >= from &&
                t < to &&
                !d.changes.some(
                    (c) =>
                        c.kind === "register" &&
                        Math.abs(Date.parse(c.at) - t) < 60_000,
                )
            );
        })
        .map((v) => ({
            at: v.registered_at,
            kind: "register" as const,
            label: `v${v.version.replace(/^v/, "")} registered`,
        }));
    return extra.length ? { ...d, changes: [...d.changes, ...extra] } : d;
}

export function NodeDetail({
    node,
    health,
    tagSummary,
    window: windowParam,
    onWindow,
    onClose,
    now,
}: {
    node: AgentNodeSummary;
    health: NodeHealth;
    tagSummary?: AgentTagSummary;
    window?: DevWindow;
    onWindow: (w: DevWindow) => void;
    onClose: () => void;
    now: number;
}) {
    const id = node.id;
    const { restarting, restart } = useRestart(id);
    const [picked, setPicked] = useState<number | null>(null);
    const details = useQuery({
        queryKey: ["node-details", id],
        queryFn: () => getNodeDetails(id),
        staleTime: 30_000,
    });
    const did = useQuery({
        queryKey: ["node-did", id],
        queryFn: ({ signal }) => getNodeDID(id, signal),
        staleTime: 300_000,
        retry: false,
    });
    const versions = useQuery({
        queryKey: ["node-versions", id],
        queryFn: ({ signal }) => getNodeVersions(id, signal),
        staleTime: 60_000,
        retry: false,
    });
    const dash = useQuery({
        queryKey: ["node-dash", id, windowParam ?? "auto"],
        queryFn: () =>
            getDeveloperDashboard({ window: windowParam, agents: [id] }),
        refetchInterval: 30_000,
        placeholderData: keepPreviousData,
    });
    const raw = dash.data;
    const d = useMemo(
        () =>
            raw ? withRegistrations(raw, versions.data?.versions) : undefined,
        [raw, versions.data],
    );
    const errors = useQuery({
        queryKey: ["node-errors", id, d?.from, d?.to],
        queryFn: ({ signal }) =>
            getFailureGroups(
                { from: d!.from, to: d!.to, agents: [id], bars: ERROR_BARS },
                signal,
            ),
        enabled: !!d,
        refetchInterval: 60_000,
        placeholderData: keepPreviousData,
    });
    const window: DevWindow = d?.window ?? windowParam ?? "24h";
    const detail: AgentNode | undefined = details.data;
    const meta = (
        detail as
            | {
                  metadata?: {
                      deployment?: {
                          platform?: string;
                          tags?: { sdk_version?: string; language?: string };
                      };
                  };
              }
            | undefined
    )?.metadata?.deployment;
    const baseUrl = node.base_url || detail?.base_url;
    const first = detail?.reasoners?.[0]?.id ?? detail?.skills?.[0]?.id;
    const granted: string[] =
        tagSummary?.approved_tags ??
        (detail as { approved_tags?: string[] } | undefined)?.approved_tags ??
        [];
    const waiting = waitingTags(tagSummary);
    const beat = beatAge(node, now);
    const registeredAt = detail?.registered_at;

    const range: LogRange | null = d
        ? picked !== null && d.series[picked]
            ? {
                  from: d.series[picked].start,
                  to: new Date(
                      Date.parse(d.series[picked].start) +
                          d.bucket_seconds * 1000,
                  ).toISOString(),
                  bucketSeconds: d.bucket_seconds,
                  picked: true,
              }
            : {
                  from: d.from,
                  to: d.to,
                  bucketSeconds: d.bucket_seconds,
                  picked: false,
              }
        : null;

    const header = (
        <header className="flex flex-col gap-3 pb-1 pt-4">
            <div className="flex items-center justify-between gap-3">
                <button
                    type="button"
                    onClick={onClose}
                    className="af-btn -ml-2.5 text-muted-foreground"
                    data-size="sm"
                >
                    <ArrowLeft aria-hidden />
                    Agent nodes
                </button>
                <div className="flex items-center gap-1.5">
                    <SegmentedControl
                        size="sm"
                        value={window}
                        onValueChange={(w) => {
                            setPicked(null);
                            onWindow(w as DevWindow);
                        }}
                        options={WINDOWS.map((w) => ({
                            value: w.value,
                            label: w.label,
                        }))}
                    />
                    <button
                        type="button"
                        className="af-btn"
                        data-size="sm"
                        onClick={() => void restart()}
                        aria-disabled={restarting || undefined}
                        aria-label={
                            restarting ? `Restarting ${id}` : `Restart ${id}`
                        }
                        title="Ask the node to restart"
                    >
                        <RefreshCw
                            aria-hidden
                            className={cn(
                                restarting && "motion-safe:animate-spin",
                            )}
                        />
                    </button>
                </div>
            </div>
            <div className="flex min-w-0 items-center gap-3">
                <NodeAvatar id={id} size="lg" health={health.key} />
                <div className="flex min-w-0 flex-col gap-1">
                    <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
                        <h1 className="af-title truncate" translate="no">
                            {id}
                        </h1>
                        <StatusChip health={health} />
                        {node.version ? (
                            <span className="af-figure rounded-md bg-field px-1.5 text-meta text-foreground">
                                v{node.version.replace(/^v/, "")}
                            </span>
                        ) : null}
                    </div>
                    <p className="af-meta">
                        {[
                            runtimeText(meta),
                            node.deployment_type === "serverless"
                                ? "Serverless"
                                : "Long-running",
                            registeredAt
                                ? `registered ${ago((now - Date.parse(registeredAt)) / 1000)} ago`
                                : "",
                            beat === null
                                ? "no heartbeat"
                                : `beat ${beat < 60_000 ? `${Math.max(1, Math.round(beat / 1000))}s` : ago(beat / 1000)} ago`,
                        ]
                            .filter(Boolean)
                            .map((t, i) => (
                                <span
                                    key={i}
                                    className="inline-flex items-center gap-1.5"
                                    title={
                                        i === 2 && registeredAt
                                            ? utcMoment(registeredAt)
                                            : i === 3 && node.last_heartbeat
                                              ? utcMoment(node.last_heartbeat)
                                              : undefined
                                    }
                                >
                                    {i > 0 ? (
                                        <span className="af-sep" aria-hidden>
                                            ·
                                        </span>
                                    ) : null}
                                    {t}
                                </span>
                            ))}
                    </p>
                </div>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
                <CopyChip label="id" value={id} />
                <CopyChip
                    label="DID"
                    value={did.data?.did}
                    display={did.data?.did ? shortDid(did.data.did) : undefined}
                />
                <CopyChip label="URL" value={baseUrl} />
                {first ? (
                    <CopyChip
                        label="curl"
                        value={curlFor(
                            globalThis.location?.origin ?? "",
                            id,
                            first,
                        )}
                        display={`POST …/execute/${id}.${first}`}
                    />
                ) : null}
                {first ? (
                    <CopyChip
                        label="SDK"
                        value={sdkCallFor(id, first)}
                        display={`app.call("${id}.${first}")`}
                    />
                ) : null}
                {granted.length || waiting.length ? (
                    <span className="flex flex-wrap items-center gap-1.5 md:ml-2">
                        {granted.map((t) => (
                            <span
                                key={t}
                                className="inline-flex h-6 items-center rounded-md bg-field px-2 text-meta text-foreground"
                                title="Approved tag"
                            >
                                {t}
                            </span>
                        ))}
                        {waiting.map((t) => (
                            <Link
                                key={t}
                                to="/access"
                                className="inline-flex h-6 items-center gap-1 rounded-md bg-gold/10 px-2 text-meta text-gold-ink"
                                title="Waiting for approval"
                            >
                                <KeyRound aria-hidden className="size-3" />
                                {t}
                            </Link>
                        ))}
                    </span>
                ) : null}
            </div>
        </header>
    );

    return (
        <article
            aria-label={`Agent node ${id}`}
            className="mx-auto flex w-full max-w-6xl flex-col gap-5"
            style={identityStyle(id)}
        >
            {header}
            {health.key !== "ready" ? (
                <StateLine health={health} baseUrl={baseUrl} />
            ) : null}
            <NodeTraffic nodeId={id} />
            {dash.error && !d ? (
                <ErrorState
                    title="Couldn't load run counts"
                    reason={(dash.error as Error).message}
                    onRetry={() => dash.refetch()}
                />
            ) : !d ? (
                <Skel className="h-64 w-full" />
            ) : (
                <SignalCharts
                    d={d}
                    runningNow={d.totals.running}
                    onPick={(i) => setPicked(picked === i ? null : i)}
                    picked={picked}
                />
            )}
            <NodeEndpoints
                nodeId={id}
                details={detail}
                d={d}
                loading={details.isLoading || !d}
            />
            {d ? (
                <ErrorGroups
                    window={window}
                    agents={[id]}
                    groups={errors.data}
                    loading={errors.isLoading}
                    error={errors.data ? null : (errors.error as Error | null)}
                />
            ) : null}
            {range ? (
                <NodeLogs
                    nodeId={id}
                    range={range}
                    onClearPick={() => setPicked(null)}
                />
            ) : null}
            <div className="grid gap-x-8 gap-y-5 md:grid-cols-2">
                <NodeCalls
                    nodeId={id}
                    from={d?.from}
                    to={d?.to}
                    window={window}
                />
                <NodeRuns
                    nodeId={id}
                    from={d?.from}
                    to={d?.to}
                    window={window}
                />
                <NodeHealthBlock
                    node={node}
                    details={detail}
                    health={health}
                    now={now}
                />
                <NodeConfig node={node} details={detail} />
            </div>
        </article>
    );
}

/** One chip line when the node isn't ready: what, and where to act. */
function StateLine({
    health,
    baseUrl,
}: {
    health: NodeHealth;
    baseUrl?: string;
}) {
    const fact =
        health.key === "waiting"
            ? "takes no calls"
            : health.key === "unreachable"
              ? "beats, but unreachable"
              : health.key === "offline"
                ? "heartbeats stopped"
                : health.key === "degraded"
                  ? "health check failing"
                  : "";
    return (
        <div role="status" className="flex min-h-row items-center gap-2 px-2">
            <StatusChip health={health} />
            {fact ? (
                <span className="text-body text-foreground">{fact}</span>
            ) : null}
            {health.key === "unreachable" && baseUrl ? (
                <code className="truncate font-mono text-meta text-muted-foreground">
                    {baseUrl}
                </code>
            ) : null}
            <span className="flex-1" />
            {health.key === "waiting" ? (
                <Link to="/access" className="af-btn" data-size="sm">
                    Review tags
                </Link>
            ) : null}
        </div>
    );
}
