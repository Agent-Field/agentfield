import { useCallback, useState, type ReactNode } from "react";
import { Link } from "react-router";
import { useQueryClient } from "@tanstack/react-query";
import { ArrowRightFromLine, ArrowUp, Braces, Check, ChevronRight, Coins, Copy, Ellipsis, GitBranch, Hourglass, Network, Play, RefreshCw, RotateCcw, ShieldAlert, ShieldX, Timer } from "lucide-react";
import { authHeaders } from "@/services/api";
import { useStepDetail } from "@/hooks/queries";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { JsonHighlightedPre } from "@/components/ui/json-syntax-highlight";
import { Skel } from "@/components/kit/Kit";
import { StatusChip } from "@/components/kit/StatusChip";
import { StatusMark } from "@/components/kit/StatusMark";
import { NodeAvatar, NodeName } from "@/components/kit/NodeAvatar";
import { DataFields } from "@/components/kit/DataFields";
import { ExecutionObservabilityPanel } from "@/components/execution";
import { cn } from "@/lib/utils";
import { normalizeExecutionStatus } from "@/utils/status";
import { retryExecutionWebhook } from "@/services/executionsApi";
import { getExecutionErrorCategoryMeta } from "@/utils/executionErrorCategory";
import type { WorkflowExecution } from "@/types/executions";
import type { WorkflowDAGExternal } from "@/types/workflows";
import { useAfter } from "./frame";
import { callVersion, formatOffset, groupRefusals, type CallNode, type Refusal, type RefusalGroup, type TraceModel } from "./traceModel";
import { formatDuration } from "@/utils/duration";

export interface CallActions {
  onReplay: (node: CallNode, input: unknown) => void;
  onRestartFrom: (node: CallNode) => void;
  onRerunOnly: (node: CallNode) => void;
  onFork: (node: CallNode) => void;
}

/**
 * The selected call: where it sits in the run, what happened, and what went in and came out. The error comes
 * before the payloads, so a failure is read before the input; logs are the second tab; provenance and copyable
 * API calls sit behind one menu and one fold, because they are for auditing, not for the first read.
 */
export function CallDetail({
  model,
  node,
  relatedNodeIds,
  onSelect,
  actions,
  refusals = null,
  errorAbove = false,
  onShowError,
}: {
  model: TraceModel;
  node: CallNode;
  relatedNodeIds: string[];
  onSelect: (id: string) => void;
  actions: CallActions;
  /** Calls this one made that the access layer refused or held. */
  refusals?: Refusal[] | null;
  /** The run's error block above already shows this call's error in full: say so instead of repeating it. */
  errorAbove?: boolean;
  onShowError?: () => void;
}) {
  const { data: execution, isLoading, isError, refetch } = useStepDetail(node.id);
  const [tab, setTab] = useState<"details" | "logs">("details");
  const showSkeleton = useAfter(isLoading);
  const ancestors: CallNode[] = [];
  for (let p = node.parent; p; p = p.parent) ancestors.unshift(p);

  return (
    <div className="flex h-full min-h-0 min-w-0 flex-col">
      {/* Where: the path from the run's first call; each step is a way back up. */}
      <header className="shrink-0 px-4 pb-2 pt-3">
        {ancestors.length ? (
          <nav aria-label="Call path" className="mb-1 flex min-w-0 items-center gap-1 overflow-hidden text-meta text-muted-foreground">
            {(ancestors.length > 3 ? [ancestors[0], null, ...ancestors.slice(-2)] : ancestors).map((a, i) =>
              a ? (
                <span key={a.id} className="flex min-w-0 items-center gap-1">
                  {i > 0 ? <ChevronRight className="size-3 shrink-0" aria-hidden /> : null}
                  <button type="button" className="truncate rounded-sm hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring" onClick={() => onSelect(a.id)}>
                    {a.step.reasoner_id}
                  </button>
                </span>
              ) : (
                <span key="more" className="flex items-center gap-1">
                  <ChevronRight className="size-3 shrink-0" aria-hidden />…
                </span>
              ),
            )}
          </nav>
        ) : null}
        <div className="flex min-w-0 items-start justify-between gap-2">
          <h2 className="af-section-title min-w-0 truncate" title={node.step.reasoner_id}>
            {node.step.reasoner_id}
          </h2>
          <CallMenu node={node} execution={execution} actions={actions} />
        </div>
        <p className="af-meta mt-1 gap-x-3">
          <StatusChip status={node.status} />
          {refusals?.length ? <BlockedChip refusals={refusals} /> : null}
          <NodeName id={node.step.agent_node_id} />
          {callVersion(node.step) ? (
            <span className="af-figure text-muted-foreground" title="Agent node version">
              {callVersion(node.step)}
            </span>
          ) : null}
          <span className="inline-flex items-center gap-1" title={node.children.length ? `Took ${formatDuration(node.endMs - node.startMs)}, ${formatDuration(node.selfMs)} of it with none of its own calls running` : "Took"}>
            <Timer aria-hidden className="size-3.5" />
            <span className="af-figure">
              {formatDuration(node.endMs - node.startMs)}
              {node.children.length ? <span className="text-faint"> / {formatDuration(node.selfMs)} own</span> : null}
            </span>
          </span>
          <span className="inline-flex items-center gap-1" title="Started, after the run's first call">
            <ArrowRightFromLine aria-hidden className="size-3.5" />
            <span className="af-figure">+{formatOffset(node.startMs - model.startMs)}</span>
          </span>
          {execution ? <CallFacts execution={execution} /> : null}
        </p>
      </header>

      <Tabs value={tab} onValueChange={(v) => setTab(v as "details" | "logs")} className="flex min-h-0 flex-1 flex-col">
        <div className="shrink-0 px-4 pb-2">
          <TabsList variant="segmented" density="cosy" className="h-8 p-0.5" aria-label="Call">
            <TabsTrigger value="details" variant="segmented" size="sm" className="px-3">
              Details
            </TabsTrigger>
            <TabsTrigger value="logs" variant="segmented" size="sm" className="px-3">
              Logs
            </TabsTrigger>
          </TabsList>
        </div>
        <TabsContent value="details" className="mt-0 min-h-0 flex-1 overflow-y-auto px-4 pb-4 data-[state=inactive]:hidden">
          {isLoading ? (
            <div aria-busy="true" className={cn("flex flex-col gap-3 pt-1", !showSkeleton && "invisible")}>
              <span role="status" className="sr-only">
                Loading the call
              </span>
              <Skel className="h-16 w-full" />
              <Skel className="h-32 w-full" />
            </div>
          ) : isError || !execution ? (
            <div role="alert" className="flex items-center justify-between gap-3 rounded-panel bg-status-error/[0.07] px-3 py-2 text-body">
              <span>This call's record did not load.</span>
              <button type="button" className="af-btn" data-variant="quiet" data-size="sm" onClick={() => void refetch()}>
                Try again
              </button>
            </div>
          ) : (
            <CallBody execution={execution} node={node} model={model} refusals={refusals} errorAbove={errorAbove} onShowError={onShowError} />
          )}
        </TabsContent>
        <TabsContent value="logs" className="mt-0 flex min-h-0 flex-1 flex-col px-2 pb-2 data-[state=inactive]:hidden">
          {tab === "logs" && execution ? <ExecutionObservabilityPanel execution={execution} relatedNodeIds={relatedNodeIds} /> : null}
        </TabsContent>
      </Tabs>
    </div>
  );
}

const tokenFormat = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });
const costFormat = new Intl.NumberFormat(undefined, { style: "currency", currency: "USD", maximumSignificantDigits: 3 });

/** Queue wait, retries, tokens, cost and instance: each only when the record has it. */
function CallFacts({ execution }: { execution: WorkflowExecution }) {
  const created = Date.parse(execution.created_at);
  const started = Date.parse(execution.started_at);
  const waitMs = Number.isFinite(created) && Number.isFinite(started) ? started - created : 0;
  return (
    <>
      {waitMs >= 1 ? (
        <span className="inline-flex items-center gap-1" title="Queued before it started">
          <Hourglass aria-hidden className="size-3.5" />
          <span className="af-figure">{formatDuration(waitMs)}</span>
        </span>
      ) : null}
      {execution.retry_count > 0 ? (
        <span className="inline-flex items-center gap-1" title="Retries">
          <RefreshCw aria-hidden className="size-3.5" />
          <span className="af-figure">{execution.retry_count}</span>
        </span>
      ) : null}
      {execution.total_tokens != null || execution.cost != null ? (
        <span className="inline-flex items-center gap-1" title="Tokens and cost the call reported">
          <Coins aria-hidden className="size-3.5" />
          <span className="af-figure">
            {execution.total_tokens != null ? `${tokenFormat.format(execution.total_tokens)} tok` : null}
            {execution.total_tokens != null && execution.cost != null ? " · " : null}
            {execution.cost != null ? costFormat.format(execution.cost) : null}
          </span>
        </span>
      ) : null}
      {execution.status_reason && execution.status_reason !== execution.error_category ? (
        <span className="text-muted-foreground" title="Status reason">
          {execution.status_reason}
        </span>
      ) : null}
      {execution.instance_id ? (
        <span className="max-w-40 truncate font-mono text-muted-foreground" title={`Instance ${execution.instance_id}`} translate="no">
          {execution.instance_id}
        </span>
      ) : null}
    </>
  );
}

/** "1 blocked": calls this one made that never ran. Red when any was refused, amber when all wait on approval. */
export function BlockedChip({ refusals, className }: { refusals: Refusal[]; className?: string }) {
  const refused = refusals.some((r) => r.kind === "refused");
  return (
    <StatusChip
      tone={refused ? "error" : "warning"}
      icon={refused ? ShieldX : ShieldAlert}
      label={`${refusals.length} blocked`}
      title={`${refusals.length.toLocaleString()} ${refusals.length === 1 ? "call was" : "calls were"} refused or held by access`}
      className={className}
    />
  );
}

function CallBody({
  execution,
  node,
  model,
  refusals,
  errorAbove,
  onShowError,
}: {
  execution: WorkflowExecution;
  node: CallNode;
  model: TraceModel;
  refusals: Refusal[] | null;
  errorAbove: boolean;
  onShowError?: () => void;
}) {
  const status = normalizeExecutionStatus(execution.status);
  const timedOut = status === "timeout";
  const category = getExecutionErrorCategoryMeta(execution.error_category);
  const external = externalFromPayload(execution.output_data) ?? node.step.external ?? null;
  const notes = execution.notes ?? [];
  const lastChildEnd = node.children.length ? Math.max(...node.children.map((c) => c.spanEndMs)) : null;
  const idleMs = timedOut && lastChildEnd != null ? node.endMs - lastChildEnd : null;

  return (
    <div className="flex min-w-0 flex-col gap-4">
      {execution.error_message ? (
        <section aria-label={timedOut ? "Why it timed out" : "Why it failed"} className={cn("rounded-panel px-3 py-2.5", timedOut ? "bg-status-warning/[0.08]" : "bg-status-error/[0.07]")}>
          <p className={cn("m-0 text-meta font-medium", timedOut ? "text-status-warning" : "text-status-error")}>
            {timedOut ? "Timed out" : "Failed"}
            {category ? <span className="font-normal text-muted-foreground"> · {category.label}</span> : null}
          </p>
          {errorAbove ? (
            // The run's error block shows this text in full; one copy on screen.
            <button
              type="button"
              onClick={onShowError}
              className="mt-1 inline-flex items-center gap-1 rounded-sm text-meta text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              <ArrowUp className="size-3.5" aria-hidden />
              Error shown above
            </button>
          ) : (
            <p className="m-0 mt-1 whitespace-pre-wrap break-words font-mono text-meta text-foreground">{execution.error_message}</p>
          )}
          {idleMs != null && idleMs > 0 && lastChildEnd != null ? (
            <p className="af-figure m-0 mt-1.5 text-meta text-muted-foreground">
              Its last call finished at +{formatOffset(lastChildEnd - model.startMs)}; nothing ran for the {formatOffset(idleMs)} after.
            </p>
          ) : null}
          {category?.diagnosticsLabel && category.diagnosticsPath ? (
            <Link to={category.diagnosticsPath} className="mt-1.5 inline-block text-meta text-foreground underline-offset-2 hover:underline">
              Open {category.diagnosticsLabel}
            </Link>
          ) : null}
        </section>
      ) : null}

      {refusals?.length ? <Blocked refusals={refusals} model={model} /> : null}

      {(execution.status === "waiting" || execution.approval_request_id) ? <Approval execution={execution} /> : null}

      {external ? <External external={external} /> : null}

      <Payload label="Input" data={execution.input_data} empty="No input" />
      <Payload label="Output" data={execution.output_data} empty={execution.error_message ? "No output. The call didn't finish." : "No output"} />

      {notes.length ? (
        <Fold label="Notes" count={notes.length} defaultOpen>
          <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
            {notes.map((note, i) => (
              <li key={i} className="text-body">
                <span className="af-figure text-meta text-muted-foreground">{new Date(note.timestamp).toLocaleTimeString()}</span> {note.message}
                {note.tags?.map((tag) => (
                  <span key={tag} className="af-chip ml-1 h-5">
                    {tag}
                  </span>
                ))}
              </li>
            ))}
          </ul>
        </Fold>
      ) : null}

      {execution.webhook_registered || execution.webhook_events?.length ? <Webhooks execution={execution} /> : null}

      <Provenance execution={execution} />
    </div>
  );
}

/** The calls this one made that never ran: who it tried, what the access layer said, and where to act on it. */
function Blocked({ refusals, model }: { refusals: Refusal[]; model: TraceModel }) {
  const groups = groupRefusals(refusals);
  return (
    <section aria-label="Blocked calls" className="min-w-0">
      <h3 className="af-label m-0 mb-1.5 flex items-center gap-1.5">
        Blocked calls <span className="af-figure font-normal text-muted-foreground">{refusals.length}</span>
      </h3>
      <ul className="m-0 flex list-none flex-col gap-2 p-0">
        {groups.map((g) => (
          <BlockedGroup key={g.key} group={g} model={model} />
        ))}
      </ul>
    </section>
  );
}

/** One kind of block. Identical blocks share a card with ×N; it opens to list each one's time. */
function BlockedGroup({ group, model }: { group: RefusalGroup; model: TraceModel }) {
  const [open, setOpen] = useState(false);
  const r = group.members[0];
  const n = group.members.length;
  const held = r.kind === "held";
  return (
    <li className="flex min-w-0 flex-col gap-0.5 rounded-panel bg-well px-3 py-2">
      <span className="flex min-w-0 items-center gap-1.5 text-body">
        <NodeAvatar id={r.target} size="xs" />
        <span className="min-w-0 truncate font-medium" translate="no">
          {r.fn}
        </span>
        <span className="min-w-0 truncate text-muted-foreground">on {r.target}</span>
        {n > 1 ? <span className="af-figure shrink-0 text-meta font-medium">×{n}</span> : null}
        <StatusChip quiet tone={held ? "warning" : "error"} icon={held ? ShieldAlert : ShieldX} label={held ? "Held" : "Refused"} className="ml-auto shrink-0" />
      </span>
      <span className="af-figure flex min-w-0 flex-wrap items-center gap-x-2 text-meta text-muted-foreground">
        <span>{r.why}</span>
        {r.policy ? <span className="truncate">· {r.policy}</span> : null}
        {n > 1 ? (
          <button
            type="button"
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
            className="inline-flex items-center gap-0.5 rounded-md text-meta text-muted-foreground hover:text-foreground"
          >
            · {n} times
            <ChevronRight className={cn("size-3 transition-transform duration-fill ease-lang motion-reduce:transition-none", open && "rotate-90")} aria-hidden />
          </button>
        ) : (
          <span>· +{formatOffset(r.at - model.startMs)}</span>
        )}
        <Link to="/access" className="ml-auto text-foreground underline-offset-2 hover:underline">
          {held ? "Review in Access" : "Open Access"}
        </Link>
      </span>
      {open ? (
        <ul className="m-0 mt-1 flex list-none flex-wrap gap-x-3 gap-y-0.5 p-0 text-meta text-muted-foreground" aria-label="Each block">
          {group.members.map((m) => (
            <li key={m.id} className="af-figure">
              +{formatOffset(m.at - model.startMs)}
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

function Payload({ label, data, empty }: { label: string; data: unknown; empty: string }) {
  const has = data != null && !(typeof data === "object" && Object.keys(data as object).length === 0);
  const [raw, setRaw] = useState(false);
  return (
    <section aria-label={label} className="min-w-0">
      <div className="mb-1.5 flex h-6 items-center justify-between gap-2">
        <h3 className="af-label m-0">{label}</h3>
        {has ? (
          <span className="flex items-center gap-0.5">
            <button
              type="button"
              className={cn("af-icon-btn !size-6", raw && "!bg-press !text-foreground")}
              aria-pressed={raw}
              title={raw ? "Show as fields" : "Show as JSON"}
              aria-label={raw ? `Show ${label.toLowerCase()} as fields` : `Show ${label.toLowerCase()} as JSON`}
              onClick={() => setRaw((v) => !v)}
            >
              <Braces aria-hidden className="size-3.5" />
            </button>
            <CopyButton text={() => JSON.stringify(data, null, 2)} label={`Copy ${label.toLowerCase()}`} />
          </span>
        ) : null}
      </div>
      {has ? (
        <div className="af-well max-h-80 min-w-0 overflow-auto px-3 py-2">
          {raw ? <JsonHighlightedPre data={data} className="text-meta leading-relaxed" /> : <DataFields data={data} />}
        </div>
      ) : (
        <p className="m-0 text-body text-muted-foreground">{empty}</p>
      )}
    </section>
  );
}

function Fold({ label, count, defaultOpen = false, children }: { label: string; count?: number; defaultOpen?: boolean; children: ReactNode }) {
  return (
    <details open={defaultOpen} className="group/fold min-w-0">
      <summary className="flex h-6 cursor-default list-none items-center gap-1 text-left [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-3.5 shrink-0 text-muted-foreground transition-transform duration-fill ease-lang group-open/fold:rotate-90 motion-reduce:transition-none" aria-hidden />
        <span className="af-label">{label}</span>
        {count != null ? <span className="af-figure text-meta text-muted-foreground">{count}</span> : null}
      </summary>
      <div className="mt-1.5">{children}</div>
    </details>
  );
}

function Provenance({ execution }: { execution: WorkflowExecution }) {
  const rows = [
    ["Caller", execution.caller_did],
    ["Target", execution.target_did],
    ["Input hash", execution.input_hash],
    ["Output hash", execution.output_hash],
  ].filter((r): r is [string, string] => Boolean(r[1]?.trim()));
  if (!rows.length) return null;
  return (
    <Fold label="Provenance" count={rows.length}>
      <dl className="af-facts !gap-y-1">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-meta">{k}</dt>
            <dd className="flex min-w-0 items-center gap-1">
              <code className="min-w-0 truncate font-mono text-meta" title={v}>
                {v.length > 40 ? `${v.slice(0, 18)}…${v.slice(-12)}` : v}
              </code>
              <CopyButton text={() => v} label={`Copy ${k.toLowerCase()}`} />
            </dd>
          </div>
        ))}
      </dl>
    </Fold>
  );
}

function Webhooks({ execution }: { execution: WorkflowExecution }) {
  const events = execution.webhook_events ?? [];
  return (
    <Fold label="Webhooks" count={events.length}>
      {events.length === 0 ? (
        <p className="m-0 text-body text-muted-foreground">Registered; no delivery yet.</p>
      ) : (
        <ul className="m-0 flex list-none flex-col gap-1 p-0">
          {events.map((ev, i) => (
            <li key={ev.id ?? i} className="flex items-center justify-between gap-2 text-meta">
              <span className="flex min-w-0 items-center gap-2">
                <StatusMark status={ev.status === "delivered" ? "succeeded" : ev.status === "failed" ? "failed" : "pending"} />
                <span className="truncate font-mono">{ev.event_type}</span>
              </span>
              <span className="af-figure flex shrink-0 items-center gap-2 text-muted-foreground">
                {ev.http_status != null ? `HTTP ${ev.http_status}` : ev.status}
                <span>{new Date(ev.created_at).toLocaleTimeString()}</span>
                {ev.status === "failed" ? (
                  <button type="button" className="af-btn" data-size="sm" onClick={() => void retryExecutionWebhook(execution.execution_id).catch(console.error)}>
                    <RefreshCw aria-hidden />
                    Retry
                  </button>
                ) : null}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Fold>
  );
}

function Approval({ execution }: { execution: WorkflowExecution }) {
  const queryClient = useQueryClient();
  const [busy, setBusy] = useState(false);
  const decide = useCallback(
    async (decision: "approved" | "rejected") => {
      if (!execution.approval_request_id || busy) return;
      setBusy(true);
      try {
        const res = await fetch("/api/v1/webhooks/approval-response", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ requestId: execution.approval_request_id, decision }),
        });
        if (!res.ok) console.error("Approval failed:", await res.json().catch(() => ({})));
        void queryClient.invalidateQueries({ queryKey: ["step-detail", execution.execution_id] });
        void queryClient.invalidateQueries({ queryKey: ["run-dag"] });
      } finally {
        setBusy(false);
      }
    },
    [busy, execution.approval_request_id, execution.execution_id, queryClient],
  );
  const pending = execution.approval_request_id && execution.approval_status === "pending";
  return (
    <section className="af-ask" data-tone="gold" aria-label="Approval">
      <div className="af-ask-body">
        <span className="af-ask-kicker">Your call</span>
        <h3 className="af-ask-title flex items-center gap-1.5">
          <ShieldAlert className="size-4 text-gold-ink" aria-hidden />
          {pending ? "This call waits for your approval" : `Approval ${execution.approval_status ?? "requested"}`}
        </h3>
        {execution.approval_requested_at ? (
          <p className="af-figure m-0 mt-1 text-meta text-muted-foreground">Asked {new Date(execution.approval_requested_at).toLocaleString()}</p>
        ) : null}
      </div>
      {pending ? (
        <div className="af-ask-foot">
          <button type="button" className="af-btn" aria-disabled={busy || undefined} onClick={() => void decide("rejected")}>
            Reject
          </button>
          <button type="button" className="af-btn" data-variant="primary" aria-disabled={busy || undefined} onClick={() => void decide("approved")}>
            {busy ? "Sending…" : "Approve"}
          </button>
        </div>
      ) : null}
    </section>
  );
}

function External({ external }: { external: WorkflowDAGExternal }) {
  const rows: [string, string | undefined][] = [
    ["Provider", external.provider],
    ["Local target", external.local_target],
    ["ARD entry", external.entry_identifier],
    ["Call path", [external.mode, external.transport].filter(Boolean).join(" · ") || undefined],
    ["Remote run", external.remote_run_id],
    ["Provider plane", external.remote_control_plane_url],
  ];
  return (
    <section aria-label="External capability" className="min-w-0">
      <h3 className="af-label m-0 mb-1.5 flex items-center gap-1.5 text-status-info">
        <Network className="size-3.5" aria-hidden />
        External capability
      </h3>
      <dl className="af-facts !gap-y-1">
        {rows
          .filter((r): r is [string, string] => Boolean(r[1]))
          .map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-meta">{k}</dt>
              <dd className="truncate font-mono text-meta" title={v}>
                {v}
              </dd>
            </div>
          ))}
      </dl>
    </section>
  );
}

function CopyButton({ text, label }: { text: () => string; label: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="af-icon-btn size-6"
      aria-label={label}
      title={label}
      onClick={() =>
        void navigator.clipboard.writeText(text()).then(() => {
          setDone(true);
          window.setTimeout(() => setDone(false), 1500);
        })
      }
    >
      {done ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
    </button>
  );
}

/** Everything else this call can do, in one menu: re-run it in three ways, and copy it as an API call. */
function CallMenu({ node, execution, actions }: { node: CallNode; execution?: WorkflowExecution; actions: CallActions }) {
  const apiUiBase = (import.meta.env.VITE_API_BASE_URL as string | undefined) || "/api/ui/v1";
  const root = apiUiBase.startsWith("http") ? apiUiBase : `${window.location.origin}${apiUiBase}`;
  const workflowId = execution?.workflow_id ?? node.step.execution_id;
  const curls: { label: string; hint: string; text: () => string }[] = [
    {
      label: "Call it again",
      hint: "POST /api/v1/execute with this call's input; starts a new run",
      text: () =>
        `curl -X POST '${window.location.origin}/api/v1/execute/${node.step.agent_node_id}.${node.step.reasoner_id}' \\\n  -H 'Content-Type: application/json' \\\n  -H 'X-API-Key: YOUR_API_KEY' \\\n  -d '${JSON.stringify({ input: execution?.input_data ?? null })}'`,
    },
    {
      label: "This call's record",
      hint: "GET …/executions/{id}/details: status, input, output, errors, notes",
      text: () => `curl -sS '${root}/executions/${node.id}/details' \\\n  -H 'X-API-Key: YOUR_API_KEY'`,
    },
    {
      label: "The run's calls",
      hint: "GET …/workflows/{run}/dag: every call with its timing",
      text: () => `curl -sS '${root}/workflows/${workflowId}/dag?mode=lightweight' \\\n  -H 'X-API-Key: YOUR_API_KEY'`,
    },
    {
      label: "The run's credential chain",
      hint: "GET …/workflows/{run}/vc-chain; save it and check with af verify",
      text: () => `# Save as audit.json, then: af verify audit.json\ncurl -sS '${root}/workflows/${workflowId}/vc-chain' \\\n  -H 'X-API-Key: YOUR_API_KEY'`,
    },
  ];
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button type="button" className="af-icon-btn size-7 shrink-0" aria-label={`More for ${node.step.reasoner_id}`}>
          <Ellipsis className="size-4" aria-hidden />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-72">
        <DropdownMenuItem className="gap-2" onSelect={() => actions.onReplay(node, execution?.input_data ?? null)}>
          <Play className="size-3.5" aria-hidden />
          Open in playground with this input
        </DropdownMenuItem>
        <DropdownMenuItem className="gap-2" onSelect={() => actions.onRestartFrom(node)}>
          <RotateCcw className="size-3.5" aria-hidden />
          Restart the run from here
        </DropdownMenuItem>
        <DropdownMenuItem className="gap-2" onSelect={() => actions.onRerunOnly(node)}>
          <RefreshCw className="size-3.5" aria-hidden />
          Rerun only this call
        </DropdownMenuItem>
        <DropdownMenuItem className="gap-2" onSelect={() => actions.onFork(node)}>
          <GitBranch className="size-3.5" aria-hidden />
          Fork from here with changes…
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuLabel className="text-meta font-normal text-muted-foreground">Copy as cURL</DropdownMenuLabel>
        {curls.map((c) => (
          <DropdownMenuItem key={c.label} className="flex flex-col items-start gap-0.5 py-1.5" onSelect={() => void navigator.clipboard.writeText(c.text())}>
            <span className="flex items-center gap-2 text-body">
              <Copy className="size-3.5" aria-hidden />
              {c.label}
            </span>
            <span className="pl-[1.375rem] text-meta text-muted-foreground">{c.hint}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function externalFromPayload(payload: unknown): WorkflowDAGExternal | null {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return null;
  const record = payload as Record<string, unknown>;
  const optIn = record.external_call_boundary === true || record.external_boundary === true || record.ard_external_boundary === true;
  const source = record.external ?? record.external_capability ?? record.ard_external ?? (optIn ? record.borrowed_capability : undefined);
  if (!source || typeof source !== "object" || Array.isArray(source)) return null;
  const ext = source as Record<string, unknown>;
  const pick = (...keys: string[]) => {
    for (const k of keys) {
      const v = ext[k];
      if (typeof v === "string" && v.trim()) return v.trim();
    }
    return undefined;
  };
  const a: WorkflowDAGExternal = {
    kind: pick("kind") ?? "ard",
    local_target: pick("local_target", "logical_id", "target", "callable"),
    provider: pick("provider", "publisher", "provider_name"),
    entry_identifier: pick("entry_identifier", "identifier", "ard_identifier"),
    adapter: pick("adapter"),
    policy: pick("policy"),
    transport: pick("transport"),
    mode: pick("mode"),
    remote_run_id: pick("remote_run_id", "provider_run_id", "run_id"),
    remote_execution_id: pick("remote_execution_id", "provider_execution_id", "execution_id"),
    remote_control_plane_url: pick("remote_control_plane_url", "provider_control_plane_url", "control_plane_url"),
  };
  return a.local_target || a.provider || a.entry_identifier || a.remote_run_id || a.remote_execution_id ? a : null;
}
