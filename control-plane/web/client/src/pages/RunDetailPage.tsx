import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useParams, useNavigate, useSearchParams, Link } from 'react-router';
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  useRunDAG,
  useCancelWorkflowTree,
  usePauseExecution,
  useRestartExecution,
  useResumeExecution,
  useSaveGoldenRun,
} from "@/hooks/queries";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Activity,
  BadgeCheck,
  ChevronDown,
  FileJson,
  FileCheck2,
  GitBranch,
  Info,
  Link2,
  PauseCircle,
  Play,
  RefreshCw,
  RotateCcw,
  Share2,
  Star,
  XCircle,
} from "lucide-react";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useRunNotification } from "@/components/ui/notification";
import { CANCEL_RUN_COPY } from "@/components/runs/RunLifecycleMenu";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { CopyIdentifierChip } from "@/components/ui/copy-identifier-chip";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import { SourceIcon } from "@/components/triggers/SourceIcon";
import { StatusChip } from "@/components/kit/StatusChip";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { IconCount } from "@/components/kit/Kit";
import { CalendarClock, ListTree, Timer } from "lucide-react";
import { ArrowUpRight } from "@/components/ui/icon-bridge";
import { normalizeExecutionStatus, isTerminalStatus } from "@/utils/status";
import { safeExternalUrl } from "@/utils/safeExternalUrl";
import { VCChainVerifiabilityWarning } from "@/components/vc/VCChainVerifiabilityWarning";
import { RunCallsView } from "@/components/runDetail/RunCallsView";
import { CallDetail, type CallActions } from "@/components/runDetail/CallDetail";
import { RunCauseLine, causeShowsError, showRunError } from "@/components/runDetail/RunCauseLine";
import { BlockedChip } from "@/components/runDetail/CallDetail";
import { buildTrace, findCause, indexRefusals, type CallNode, type Refusal } from "@/components/runDetail/traceModel";
import { fetchRunAccessDecisions } from "@/services/runLogApi";
import type {
  TriggerInfo,
  WebhookFailurePreview,
  WebhookRunSummary,
  WorkflowDAGLightweightNode,
  WorkflowDAGLightweightResponse,
} from "@/types/workflows";
import {
  retryExecutionWebhook,
  getExecutionDetails,
} from "@/services/executionsApi";
import {
  downloadWorkflowShareFile,
  downloadWorkflowVCAuditFile,
  getWorkflowVCChain,
  getWorkflowVCChainSummary,
} from "@/services/vcApi";
import { formatDuration } from "@/utils/duration";

// ─── Helpers ──────────────────────────────────────────────────────────────────


/** Compact display for long session/actor strings in the meta row. */
function truncateEnd(s: string, max: number): string {
  if (s.length <= max) return s;
  return `${s.slice(0, Math.max(0, max - 1))}…`;
}

const RUN_DETAIL_TITLE_MAX_CHARS = 42;

const ZERO_WEBHOOK_SUMMARY: WebhookRunSummary = {
  steps_with_webhook: 0,
  total_deliveries: 0,
  failed_deliveries: 0,
};

function pickRestartNode(
  timeline: WorkflowDAGLightweightNode[] | undefined,
): WorkflowDAGLightweightNode | undefined {
  return (
    timeline?.find((node) => {
      const status = normalizeExecutionStatus(node.status);
      return (
        status === "failed" || status === "timeout" || status === "cancelled"
      );
    }) ??
    timeline?.find((node) => node.workflow_depth === 0) ??
    timeline?.[0]
  );
}

function RunContextHint({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          className="inline-flex size-5 shrink-0 items-center justify-center rounded-sm text-muted-foreground/45 transition-colors hover:bg-muted hover:text-muted-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          aria-label={label}
        >
          <Info className="size-3" strokeWidth={2.25} />
        </button>
      </TooltipTrigger>
      <TooltipContent
        side="top"
        className="max-w-[min(18rem,calc(100vw-1.5rem))] border border-border bg-popover px-2.5 py-2 text-left text-micro-plus leading-snug text-popover-foreground shadow-md"
      >
        {children}
      </TooltipContent>
    </Tooltip>
  );
}

type RunParticipantsSource = "api_agent" | "timeline_agent" | "reasoner";

/** Distinct participant ids for the run: API rollup agent ids, else timeline agent_node_id, else reasoner_id. */
function deriveRunParticipants(dag: WorkflowDAGLightweightResponse): {
  ids: string[];
  source: RunParticipantsSource;
} {
  const api = (dag.unique_agent_node_ids ?? [])
    .map((id) => id.trim())
    .filter(Boolean);
  if (api.length > 0) {
    return { ids: [...new Set(api)].sort(), source: "api_agent" };
  }
  const fromTimeline = new Set<string>();
  for (const n of dag.timeline ?? []) {
    const id = n.agent_node_id?.trim();
    if (id) fromTimeline.add(id);
  }
  if (fromTimeline.size > 0) {
    return { ids: [...fromTimeline].sort(), source: "timeline_agent" };
  }
  const reasoners = new Set<string>();
  for (const n of dag.timeline ?? []) {
    const id = n.reasoner_id?.trim();
    if (id) reasoners.add(id);
  }
  return { ids: [...reasoners].sort(), source: "reasoner" };
}

function RunContextWebhooksCard({
  trigger,
  summary,
  failures,
  onSelectStep,
  onRefetchDag,
}: {
  trigger?: TriggerInfo;
  summary: WebhookRunSummary;
  failures: WebhookFailurePreview[];
  onSelectStep: (executionId: string) => void;
  onRefetchDag: () => void;
}) {
  const navigate = useNavigate();
  const [retrying, setRetrying] = useState<Record<string, boolean>>({});
  const [retryAllBusy, setRetryAllBusy] = useState(false);
  const [retryErr, setRetryErr] = useState<string | null>(null);

  const steps = summary.steps_with_webhook;
  const total = summary.total_deliveries;
  const failed = summary.failed_deliveries;
  const succeeded = Math.max(0, total - failed);
  const outboundEmpty = steps === 0 && total === 0;
  const inboundEmpty = !trigger;
  const empty = outboundEmpty && inboundEmpty;
  const pendingRegistrations = steps > 0 && total === 0;

  const runRetry = async (executionId: string) => {
    setRetryErr(null);
    setRetrying((r) => ({ ...r, [executionId]: true }));
    try {
      await retryExecutionWebhook(executionId);
      onRefetchDag();
    } catch (e) {
      setRetryErr(e instanceof Error ? e.message : "Retry failed");
    } finally {
      setRetrying((r) => {
        const n = { ...r };
        delete n[executionId];
        return n;
      });
    }
  };

  const runRetryAll = async () => {
    if (failures.length === 0) return;
    setRetryErr(null);
    setRetryAllBusy(true);
    try {
      for (const f of failures) {
        await retryExecutionWebhook(f.execution_id);
      }
      onRefetchDag();
    } catch (e) {
      setRetryErr(e instanceof Error ? e.message : "Retry failed");
    } finally {
      setRetryAllBusy(false);
    }
  };

  return (
    <Card
      className={cn(
        "min-w-0 border-border/80 shadow-none",
        empty && "border-dashed border-border/50 bg-muted/15",
      )}
    >
      <CardContent className={cn("p-3", empty && "py-2.5")}>
        <div
          className={cn("flex items-center gap-0.5", empty ? "mb-0.5" : "mb-2")}
        >
          <p className="text-micro font-medium text-muted-foreground">
            Webhooks
          </p>
          <RunContextHint label="About run-level webhook summary">
            Inbound: the trigger that dispatched this run, if any. Outbound:
            HTTP callbacks registered on steps in this run and delivery attempts
            recorded by the control plane. Failed deliveries listed below can be
            retried here.
          </RunContextHint>
        </div>

        {/* INBOUND */}
        <div className="mb-2">
          <p className="mb-1 text-micro text-muted-foreground/75">
            Inbound
          </p>
          {trigger ? (
            <button
              type="button"
              onClick={() => {
                navigate(
                  `/triggers?trigger=${encodeURIComponent(trigger.trigger_id)}` +
                    (trigger.event_id
                      ? `&event=${encodeURIComponent(trigger.event_id)}`
                      : ""),
                );
              }}
              className="group flex w-full items-center gap-2 rounded-md border border-border/60 bg-muted/30 px-2 py-1.5 text-left transition-colors hover:border-border hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              title={`View this trigger — ${trigger.event_type || "all events"}`}
            >
              <SourceIcon source={trigger.source_name} size="compact" />
              <div className="min-w-0 flex-1">
                <p className="truncate text-xs font-medium lowercase">
                  {trigger.source_name}
                </p>
                <p className="truncate font-mono text-micro text-muted-foreground">
                  {trigger.event_type || "all events"}
                </p>
              </div>
              <ArrowUpRight
                className="size-3.5 shrink-0 text-muted-foreground transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
                aria-hidden
              />
            </button>
          ) : (
            <p className="text-micro-plus leading-tight text-muted-foreground">
              Not triggered by a webhook — invoked directly or by another
              reasoner.
            </p>
          )}
        </div>

        {/* OUTBOUND */}
        <div
          className={cn(
            "border-t border-border/40 pt-2",
            outboundEmpty && "border-dashed",
          )}
        >
          <p className="mb-1 text-micro text-muted-foreground/75">
            Outbound
          </p>
          {outboundEmpty ? (
            <p className="text-micro-plus leading-tight text-muted-foreground">
              No outbound webhooks — register a webhook URL on the reasoner to
              receive callbacks.
            </p>
          ) : pendingRegistrations ? (
            <p className="text-xs text-foreground">
              {steps} step{steps === 1 ? "" : "s"} registered for callbacks — no
              delivery attempts recorded yet.
            </p>
          ) : (
            <p className="text-xs text-foreground">
              {steps} step{steps === 1 ? "" : "s"} with callbacks · {total}{" "}
              delivery
              {total === 1 ? "" : "ies"}
              {succeeded > 0 ? ` · ${succeeded} succeeded` : ""}
              {failed > 0 ? ` · ${failed} failed` : ""}
            </p>
          )}
        </div>

        {failures.length > 0 ? (
          <div className="mt-2 space-y-1.5 border-t border-border/60 pt-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-micro font-medium text-muted-foreground">
                Failed deliveries
              </p>
              {failures.length > 1 ? (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  className="h-6 gap-1 px-2 text-micro"
                  aria-disabled={(retryAllBusy) || undefined}
                  onClick={() => void runRetryAll()}
                >
                  {retryAllBusy ? (
                    <RefreshCw className="size-3 animate-spin" />
                  ) : (
                    <RefreshCw className="size-3" />
                  )}
                  Retry all
                </Button>
              ) : null}
            </div>
            <ul className="max-h-40 space-y-1.5 overflow-y-auto pr-0.5">
              {failures.map((f) => {
                const label =
                  f.reasoner_id?.trim() ||
                  f.agent_node_id?.trim() ||
                  f.execution_id.slice(0, 12);
                const busy = Boolean(retrying[f.execution_id]);
                return (
                  <li
                    key={f.execution_id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-md bg-muted/40 px-2 py-1.5 text-micro-plus"
                  >
                    <div className="min-w-0 flex-1">
                      <p
                        className="truncate font-medium text-foreground"
                        title={label}
                      >
                        {label}
                      </p>
                      <p className="truncate font-mono text-micro text-muted-foreground">
                        {f.event_type}
                        {f.http_status != null
                          ? ` · HTTP ${f.http_status}`
                          : ""}
                      </p>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        className="h-6 px-2 text-micro"
                        onClick={() => onSelectStep(f.execution_id)}
                      >
                        Step
                      </Button>
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        className="h-6 gap-1 px-2 text-micro"
                        aria-disabled={(busy) || undefined}
                        onClick={() => void runRetry(f.execution_id)}
                      >
                        {busy ? (
                          <RefreshCw className="size-3 animate-spin" />
                        ) : (
                          <RefreshCw className="size-3" />
                        )}
                        Retry
                      </Button>
                    </div>
                  </li>
                );
              })}
            </ul>
          </div>
        ) : null}

        {retryErr ? (
          <p className="mt-1.5 text-micro text-destructive">{retryErr}</p>
        ) : null}

        {!outboundEmpty ? (
          <p
            className={cn(
              "mt-1.5 text-micro leading-snug text-muted-foreground",
              failures.length === 0 && "opacity-80",
            )}
          >
            {failures.length === 0
              ? "Select a step to see each delivery attempt, HTTP status, and retry failed sends."
              : "Use Step to open the execution in the detail panel, or Retry to resend from the control plane."}
          </p>
        ) : null}
      </CardContent>
    </Card>
  );
}

// ─── Main page ────────────────────────────────────────────────────────────────


export function RunDetailPage() {
  const { runId } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { data: dag, isLoading, isError, error } = useRunDAG(runId);
  const cancelTreeMutation = useCancelWorkflowTree();
  const pauseMutation = usePauseExecution();
  const restartMutation = useRestartExecution();
  const resumeMutation = useResumeExecution();
  const saveGoldenMutation = useSaveGoldenRun();
  const showRunNotification = useRunNotification();
  const [cancelDialogOpen, setCancelDialogOpen] = useState(false);
  const [forkDialogOpen, setForkDialogOpen] = useState(false);
  const [forkExecutionId, setForkExecutionId] = useState<string | null>(null);
  const [forkReuse, setForkReuse] = useState<
    "succeeded-before" | "all-succeeded" | "none"
  >("succeeded-before");
  const [forkModel, setForkModel] = useState("");
  const [forkReason, setForkReason] = useState("");
  const [lifecycleBusy, setLifecycleBusy] = useState<
    null | "pause" | "resume" | "cancel" | "restart" | "fork" | "golden"
  >(null);

  const [selectedStepId, setSelectedStepId] = useState<string | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const model = useMemo(() => buildTrace(dag?.timeline), [dag?.timeline]);
  const cause = useMemo(() => (model ? findCause(model) : null), [model]);
  const errorAboveId = cause && causeShowsError(cause) ? cause.node.id : null;

  // Calls the access layer refused or held never become executions; their access-policy decisions name the run and
  // the call that made them. Read by run, never guessed from error text.
  const { data: decisionPage } = useQuery({
    queryKey: ["run-policy-decisions", dag?.root_workflow_id],
    queryFn: () => fetchRunAccessDecisions(dag!.root_workflow_id),
    enabled: Boolean(dag?.root_workflow_id),
    retry: false,
    staleTime: 30_000,
  });
  const refusals = useMemo(() => (model ? indexRefusals(model, decisionPage?.items) : null), [model, decisionPage]);
  const blocked = useMemo(() => {
    const all: Refusal[] = [];
    for (const list of refusals?.values() ?? []) all.push(...list);
    return all.sort((a, b) => a.at - b.at);
  }, [refusals]);

  const participants = useMemo(() => {
    if (!dag) {
      return { ids: [] as string[], source: "api_agent" as const };
    }
    return deriveRunParticipants(dag);
  }, [dag]);

  const workflowIdForVc = dag?.root_workflow_id || runId || "";
  const { data: vcChain } = useQuery({
    queryKey: ["workflow-vc-chain-summary", workflowIdForVc],
    queryFn: () => getWorkflowVCChainSummary(workflowIdForVc),
    enabled: Boolean(workflowIdForVc),
    retry: false,
    staleTime: 60_000,
  });

  // `?step=<execution_id>` arrives from links to one call (a log line, a failure group) and is
  // kept in the URL as the person moves, so a link to a call is a copy of the address bar. It preselects once,
  // when the run has it; with none, the call where the run went wrong is selected, else the run's first call.
  const [searchParams, setSearchParams] = useSearchParams();
  const requestedStepId = searchParams.get("step");
  const appliedStepRef = useRef<string | null>(null);

  useEffect(() => {
    if (!model) return;
    if (requestedStepId && appliedStepRef.current !== requestedStepId && model.byId.has(requestedStepId)) {
      appliedStepRef.current = requestedStepId;
      setSelectedStepId(requestedStepId);
      return;
    }
    if (!selectedStepId || !model.byId.has(selectedStepId)) {
      setSelectedStepId(cause?.node.id ?? model.root.id);
    }
  }, [model, cause, selectedStepId, requestedStepId]);

  const selectStep = useCallback(
    (id: string) => {
      setSelectedStepId(id);
      appliedStepRef.current = id;
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set("step", id);
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  // "/" finds a call and "E" steps to the cause from anywhere on the page, unless the person is typing.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName))) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "/" && searchRef.current) {
        e.preventDefault();
        searchRef.current.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const isSingleStep = (dag?.total_nodes ?? 0) <= 1;
  const shortId = runId ? runId.substring(0, 12) : "—";

  const rootNodeForActions =
    dag?.timeline.find((n) => n.workflow_depth === 0) ?? dag?.timeline[0];
  const restartNodeForActions = pickRestartNode(dag?.timeline);
  const actionRunLabel =
    dag?.run_metadata?.display_name?.trim() ||
    dag?.workflow_name?.trim() ||
    (rootNodeForActions?.agent_node_id && rootNodeForActions?.reasoner_id
      ? `${rootNodeForActions.agent_node_id}.${rootNodeForActions.reasoner_id}`
      : (rootNodeForActions?.reasoner_id ?? "run"));
  const actionRootExecutionId = rootNodeForActions?.execution_id;
  const actionRestartExecutionId =
    restartNodeForActions?.execution_id ?? actionRootExecutionId;
  const lineage = dag?.lineage;
  const golden = dag?.golden;

  const handleRestartFromRoot = async (
    reuse: "succeeded-before" | "all-succeeded" | "none" = "succeeded-before",
  ) => {
    if (!actionRestartExecutionId || !runId) return;
    setLifecycleBusy(reuse === "none" ? "fork" : "restart");
    try {
      const targetExecutionId = forkExecutionId ?? actionRestartExecutionId;
      const restarted = await restartMutation.mutateAsync({
        executionId: targetExecutionId,
        request: {
          scope: "workflow",
          reuse,
          fork: reuse === "none",
        },
      });
      showRunNotification({
        type: "success",
        eventKind: "resume",
        title: reuse === "none" ? "Fresh run started" : "Restarted",
        message: `${actionRunLabel} started as ${restarted.run_id.slice(0, 8)}.`,
        runId: restarted.run_id,
        runLabel: actionRunLabel,
      });
      navigate(`/runs/${restarted.run_id}`);
    } catch (err) {
      showRunNotification({
        type: "error",
        eventKind: "error",
        title: "Restart failed",
        message: err instanceof Error ? err.message : "Unable to restart run.",
        runId,
        runLabel: actionRunLabel,
      });
    } finally {
      setLifecycleBusy(null);
    }
  };

  const handleStartFork = async () => {
    if (!actionRestartExecutionId || !runId) return;
    setLifecycleBusy("fork");
    try {
      const context = forkModel.trim()
        ? { model: forkModel.trim() }
        : undefined;
      const restarted = await restartMutation.mutateAsync({
        executionId: forkExecutionId ?? actionRestartExecutionId,
        request: {
          scope: "workflow",
          reuse: forkReuse,
          fork: true,
          reason: forkReason.trim() || undefined,
          context,
        },
      });
      setForkDialogOpen(false);
      setForkExecutionId(null);
      showRunNotification({
        type: "success",
        eventKind: "resume",
        title: "Fork started",
        message: `${actionRunLabel} forked as ${restarted.run_id.slice(0, 8)}.`,
        runId: restarted.run_id,
        runLabel: actionRunLabel,
      });
      navigate(`/runs/${restarted.run_id}`);
    } catch (err) {
      showRunNotification({
        type: "error",
        eventKind: "error",
        title: "Fork failed",
        message: err instanceof Error ? err.message : "Unable to start fork.",
        runId,
        runLabel: actionRunLabel,
      });
    } finally {
      setLifecycleBusy(null);
    }
  };

  const handleRestartWorkflowFromNode = async (node: {
    execution_id: string;
    reasoner_id: string;
  }) => {
    if (!runId) return;
    setLifecycleBusy("restart");
    try {
      const restarted = await restartMutation.mutateAsync({
        executionId: node.execution_id,
        request: { scope: "workflow", reuse: "succeeded-before" },
      });
      showRunNotification({
        type: "success",
        eventKind: "resume",
        title: "Restarted",
        message: `${node.reasoner_id} started as ${restarted.run_id.slice(0, 8)}.`,
        runId: restarted.run_id,
        runLabel: node.reasoner_id,
      });
      navigate(`/runs/${restarted.run_id}`);
    } catch (err) {
      showRunNotification({
        type: "error",
        eventKind: "error",
        title: "Restart failed",
        message:
          err instanceof Error
            ? err.message
            : "Unable to restart from this node.",
        runId,
        runLabel: node.reasoner_id,
      });
    } finally {
      setLifecycleBusy(null);
    }
  };

  const handleRerunNodeOnly = async (node: {
    execution_id: string;
    reasoner_id: string;
  }) => {
    if (!runId) return;
    setLifecycleBusy("restart");
    try {
      const restarted = await restartMutation.mutateAsync({
        executionId: node.execution_id,
        request: { scope: "execution", reuse: "succeeded-before" },
      });
      showRunNotification({
        type: "success",
        eventKind: "resume",
        title: "Node rerun started",
        message: `${node.reasoner_id} started as ${restarted.run_id.slice(0, 8)}.`,
        runId: restarted.run_id,
        runLabel: node.reasoner_id,
      });
      navigate(`/runs/${restarted.run_id}`);
    } catch (err) {
      showRunNotification({
        type: "error",
        eventKind: "error",
        title: "Rerun failed",
        message:
          err instanceof Error ? err.message : "Unable to rerun this node.",
        runId,
        runLabel: node.reasoner_id,
      });
    } finally {
      setLifecycleBusy(null);
    }
  };

  const handleSaveGolden = async () => {
    if (!runId) return;
    setLifecycleBusy("golden");
    try {
      await saveGoldenMutation.mutateAsync({
        runId,
        name: dag?.workflow_name || actionRunLabel,
        tags: ["regression"],
      });
      showRunNotification({
        type: "success",
        eventKind: "resume",
        title: "Golden run saved",
        message: `${actionRunLabel} is available for future forks.`,
        runId,
        runLabel: actionRunLabel,
      });
      void queryClient.invalidateQueries({ queryKey: ["run-dag", runId] });
    } catch (err) {
      showRunNotification({
        type: "error",
        eventKind: "error",
        title: "Save failed",
        message:
          err instanceof Error ? err.message : "Unable to save golden run.",
        runId,
        runLabel: actionRunLabel,
      });
    } finally {
      setLifecycleBusy(null);
    }
  };

  // ─── Loading state ──────────────────────────────────────────────────────────
  if (isLoading) {
    return (
      <div className="flex min-w-0 flex-col gap-4 h-[calc(100vh-8rem)]">
        <div className="flex flex-shrink-0 flex-col gap-2 border-b border-border/50 pb-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex min-w-0 flex-1 flex-col gap-2">
            <div className="flex flex-wrap items-center gap-2.5">
              <Skeleton className="h-8 w-36 sm:w-48" />
              <Skeleton className="h-9 w-[6rem] rounded-lg" />
              <Skeleton className="h-9 w-[7.25rem] rounded-lg" />
              <Skeleton className="h-8 w-24 rounded-md" />
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Skeleton className="h-4 w-64 max-w-full" />
            </div>
          </div>
          <div className="flex gap-1.5 shrink-0">
            <Skeleton className="h-8 w-[4.5rem]" />
            <Skeleton className="h-8 w-24" />
          </div>
        </div>
        <Skeleton className="flex-1 w-full" />
      </div>
    );
  }

  // ─── Error state ────────────────────────────────────────────────────────────
  if (isError) {
    return (
      <div className="flex min-w-0 flex-col gap-4">
        <h1 className="text-2xl font-semibold tracking-tight">Run {shortId}</h1>
        <div className="rounded-md bg-destructive/10 border border-destructive/20 p-4 text-sm text-destructive">
          {error instanceof Error ? error.message : "Failed to load run"}
        </div>
      </div>
    );
  }

  // ─── Empty state ────────────────────────────────────────────────────────────
  if (!dag) {
    return (
      <div className="flex min-w-0 flex-col gap-4">
        <h1 className="text-2xl font-semibold tracking-tight">Run {shortId}</h1>
        <p className="text-sm text-muted-foreground">
          No data available for this run.
        </p>
      </div>
    );
  }

  const rootNode =
    dag.timeline.find((n) => n.workflow_depth === 0) ?? dag.timeline[0];
  const workflowId = dag.root_workflow_id || runId || "";

  const serverWorkflowIssuerDid =
    dag.workflow_issuer_did?.trim() ||
    vcChain?.workflow_vc?.issuer_did?.trim() ||
    "";

  const runTitle = dag.run_metadata?.display_name?.trim() || dag.workflow_name?.trim() || rootNode?.reasoner_id || "Run";
  const runTitleDisplay = truncateEnd(runTitle, RUN_DETAIL_TITLE_MAX_CHARS);
  const runStatus = normalizeExecutionStatus(dag.workflow_status);

  // The meta line: the run's status, then its size and time, each said once. Depth is drawn by the call tree's
  // indentation and is not repeated here.
  const callCount = model?.size ?? dag.total_nodes;
  const rootReasonerNote =
    dag.workflow_name?.trim() && rootNode?.reasoner_id && rootNode.reasoner_id !== runTitle ? rootNode.reasoner_id : null;
  const startedLabel = model
    ? new Date(model.startMs).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })
    : null;

  const sessionTrim = dag.session_id?.trim();
  const actorTrim = dag.actor_id?.trim();

  const callActions: CallActions = {
    onReplay: (node: CallNode, input: unknown) =>
      navigate(`/playground/${node.step.agent_node_id}.${node.step.reasoner_id}`, { state: { replayInput: input } }),
    onRestartFrom: (node: CallNode) => void handleRestartWorkflowFromNode({ execution_id: node.id, reasoner_id: node.step.reasoner_id }),
    onRerunOnly: (node: CallNode) => void handleRerunNodeOnly({ execution_id: node.id, reasoner_id: node.step.reasoner_id }),
    onFork: (node: CallNode) => {
      setForkExecutionId(node.id);
      setForkDialogOpen(true);
    },
  };

  return (
    <div className="flex min-w-0 flex-col h-[calc(100vh-8rem)] max-w-full overflow-hidden">
      {/* ─── Header: what ran, how it ended, and where it went wrong ─────── */}
      <header className="mb-3 flex min-w-0 flex-shrink-0 flex-col gap-1.5 pt-4">
        <div className="flex min-w-0 flex-col gap-2 sm:flex-row sm:items-start sm:justify-between sm:gap-4">
          <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-2">
            <h1
              className="af-title min-w-0"
              title={runTitle !== runTitleDisplay ? runTitle : undefined}
            >
              {runTitleDisplay}
            </h1>
            {golden ? (
              <Badge
                variant="metadata"
                size="sm"
                className="af-chip shrink-0 gap-1 text-gold-ink"
                title={golden.name || "Golden run"}
                showIcon={false}
              >
                <Star
                  className={cn("size-3", statusTone.warning.accent)}
                  aria-hidden
                />
                Golden
              </Badge>
            ) : null}
            {lineage?.source_run_id ? (
              <Link
                to={`/runs/${encodeURIComponent(lineage.source_run_id)}`}
                className="af-chip shrink-0"
                title={`Source run ${lineage.source_run_id}`}
              >
                <GitBranch aria-hidden />
                {lineage.kind === "fork" ? "Forked" : "Restarted"}
              </Link>
            ) : null}
            {lineage?.restarted_as?.run_id ? (
              <Link
                to={`/runs/${encodeURIComponent(lineage.restarted_as.run_id)}`}
                className="af-chip shrink-0"
                title={`Restarted as ${lineage.restarted_as.run_id}`}
              >
                <RotateCcw aria-hidden />
                Restarted as
              </Link>
            ) : null}
            {dag.run_metadata?.labels?.slice(0, 3).map((label) => (
              <span key={label} className="af-chip">{label}</span>
            ))}
            {(dag.run_metadata?.labels?.length ?? 0) > 3 ? (
              <span className="af-chip">+{(dag.run_metadata?.labels?.length ?? 0) - 3}</span>
            ) : null}
            {dag.run_metadata?.links?.map((link) => {
              const href = safeExternalUrl(link.url);
              return href ? (
                <a key={link.url} href={href} target="_blank" rel="noopener noreferrer" className="af-chip shrink-0 hover:bg-press">
                  {link.label || link.url}
                </a>
              ) : null;
            })}
          </div>

        <div className="flex flex-wrap items-center gap-1.5 shrink-0 sm:justify-end">
          {actionRootExecutionId && isTerminalStatus(dag.workflow_status) ? (
            <>
              <Button
                variant={["failed", "timeout"].includes(normalizeExecutionStatus(dag.workflow_status)) ? "default" : "outline"}
                size="sm"
                className="gap-1.5"
                aria-disabled={(lifecycleBusy !== null) || undefined}
                onClick={() => void handleRestartFromRoot()}
              >
                {lifecycleBusy === "restart" ? (
                  <Activity className="size-3.5 animate-spin" aria-hidden />
                ) : (
                  <RotateCcw className="size-3.5" aria-hidden />
                )}
                Restart run
              </Button>
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="size-8"
                    aria-disabled={(lifecycleBusy !== null) || undefined}
                    aria-label="More restart actions"
                  >
                    <ChevronDown className="size-3.5" aria-hidden />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-52">
                  <DropdownMenuLabel className="text-xs font-normal text-muted-foreground">
                    Recovery
                  </DropdownMenuLabel>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem
                    className="gap-2 text-xs"
                    onClick={() => setForkDialogOpen(true)}
                  >
                    <GitBranch
                      className={cn("size-3.5", statusTone.info.accent)}
                      aria-hidden
                    />
                    Fork with changes
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    className="gap-2 text-xs"
                    onClick={() => void handleRestartFromRoot("none")}
                  >
                    <RefreshCw className="size-3.5" aria-hidden />
                    Fresh rerun
                  </DropdownMenuItem>
                  {lineage?.source_run_id ? (
                    <DropdownMenuItem
                      className="gap-2 text-xs"
                      onClick={() =>
                        navigate(
                          `/runs/compare?a=${lineage.source_run_id}&b=${runId}`,
                        )
                      }
                    >
                      <GitBranch className="size-3.5" aria-hidden />
                      Compare with source
                    </DropdownMenuItem>
                  ) : null}
                  <DropdownMenuSeparator />
                  <DropdownMenuItem
                    className="gap-2 text-xs"
                    disabled={
                      Boolean(golden) ||
                      normalizeExecutionStatus(dag.workflow_status) !==
                        "succeeded"
                    }
                    onClick={() => void handleSaveGolden()}
                  >
                    <Star
                      className={cn("size-3.5", statusTone.warning.accent)}
                      aria-hidden
                    />
                    {golden ? "Golden run saved" : "Save as golden run"}
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </>
          ) : null}

          {/* Replay */}
          <Button
            variant="ghost"
            size="sm"
            className="h-8 text-xs"
            onClick={async () => {
              const agentNodeId = rootNode?.agent_node_id;
              const reasonerId = rootNode?.reasoner_id;
              const execId = rootNode?.execution_id;
              const target =
                agentNodeId && reasonerId
                  ? `${agentNodeId}.${reasonerId}`
                  : (agentNodeId ?? reasonerId ?? "");
              let replayInput: unknown = null;
              if (execId) {
                try {
                  const details = await getExecutionDetails(execId);
                  replayInput = details.input_data;
                } catch {
                  /* best effort */
                }
              }
              navigate(`/playground${target ? `/${target}` : ""}`, {
                state: { replayInput },
              });
            }}
          >
            <RotateCcw className="size-3.5 mr-1" />
            Replay
          </Button>


          {/* Export: the run as an offline page, or its provenance for an audit. */}
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                variant="ghost"
                size="sm"
                className="h-8 gap-1.5 px-3"
                aria-label="Share or export this run"
              >
                <Share2
                  className="size-3.5 shrink-0 text-muted-foreground"
                  aria-hidden
                />
                <span className="text-xs font-medium">Share</span>
                <ChevronDown
                  className="size-3.5 shrink-0 opacity-60"
                  aria-hidden
                />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-64">
              <DropdownMenuItem
                className="flex cursor-pointer flex-col items-start gap-0.5 py-2"
                aria-disabled={((dag?.total_nodes ?? 0) === 0) || undefined}
                onClick={() => {
                  if ((dag?.total_nodes ?? 0) === 0) return;
                  void downloadWorkflowShareFile(workflowId).catch((e) =>
                    console.error(e),
                  );
                }}
              >
                <span className="flex items-center gap-2 text-sm font-medium">
                  <Share2 className="size-4 shrink-0" />
                  Download as an offline page
                </span>
                <span className="pl-6 text-xs text-muted-foreground">
                  {(dag?.total_nodes ?? 0) === 0 ? "Nothing to share until the run has a call" : "One HTML file anyone can open"}
                </span>
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuLabel className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground">
                <BadgeCheck className="size-3.5" aria-hidden />
                Provenance
              </DropdownMenuLabel>
              <DropdownMenuItem
                className="flex cursor-pointer flex-col items-start gap-0.5 py-2"
                onClick={() => {
                  void (async () => {
                    try {
                      const data = await getWorkflowVCChain(workflowId);
                      const blob = new Blob([JSON.stringify(data, null, 2)], {
                        type: "application/json",
                      });
                      const url = URL.createObjectURL(blob);
                      window.open(url, "_blank", "noopener,noreferrer");
                      window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
                    } catch (e) {
                      console.error(e);
                    }
                  })();
                }}
              >
                <span className="flex items-center gap-2 text-sm font-medium">
                  <Link2 className="size-4 shrink-0" />
                  Preview VC chain
                </span>
                <span className="pl-6 text-xs text-muted-foreground">
                  Authenticated fetch — JSON in a new tab
                </span>
              </DropdownMenuItem>
              <DropdownMenuItem
                className="flex cursor-pointer flex-col items-start gap-0.5 py-2"
                onClick={() => {
                  void downloadWorkflowVCAuditFile(workflowId).catch((e) =>
                    console.error(e),
                  );
                }}
              >
                <span className="flex items-center gap-2 text-sm font-medium">
                  <FileJson className="size-4 shrink-0" />
                  Download VC audit JSON
                </span>
                <span className="pl-6 text-xs text-muted-foreground">
                  Same shape as GET /workflows/…/vc-chain — use with{" "}
                  <code className="text-micro">af verify</code>
                </span>
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem asChild>
                <Link
                  to="/verify"
                  className="flex cursor-pointer flex-col items-start gap-0.5 py-2"
                >
                  <span className="flex items-center gap-2 text-sm font-medium">
                    <FileCheck2 className="size-4 shrink-0" />
                    Open Audit tool
                  </span>
                  <span className="pl-6 text-xs text-muted-foreground">
                    Upload the file you downloaded for cryptographic checks
                  </span>
                </Link>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>

          {/* Lifecycle cluster — Pause / Resume / Cancel.
              Pause/Resume still target the ROOT execution's own status
              (a run can be aggregate-'running' while the root is already
              'paused' because in-flight children keep going). Cancel
              targets the AGGREGATE workflow status — when the root has
              terminated but children are still flagged running (zombied
              fan-out), the user still needs an escape hatch. The cancel
              button hits a bottom-up cancel-tree endpoint that walks the
              whole run rather than a single execution. */}
          {(() => {
            const rootNodeForStatus =
              dag.timeline.find((n) => n.workflow_depth === 0) ??
              dag.timeline[0];
            const rootStatus = normalizeExecutionStatus(
              rootNodeForStatus?.status ?? dag.workflow_status,
            );
            const aggregateStatus = normalizeExecutionStatus(
              dag.workflow_status,
            );
            const isRunning = rootStatus === "running";
            const isPaused = rootStatus === "paused";
            // Cancel is allowed whenever there is anything left to cancel —
            // i.e. the aggregate workflow has not reached a terminal state.
            const showCancel = !isTerminalStatus(aggregateStatus);
            // Pause/Resume require a live root execution.
            const rootExecId = rootNodeForStatus?.execution_id;
            const showPause = isRunning && !!rootExecId;
            const showResume = isPaused && !!rootExecId;
            if (!showCancel && !showPause && !showResume) return null;

            const busy = lifecycleBusy !== null;

            const runLabelForNotif =
              dag.workflow_name?.trim() ||
              (rootNodeForStatus?.agent_node_id &&
              rootNodeForStatus?.reasoner_id
                ? `${rootNodeForStatus.agent_node_id}.${rootNodeForStatus.reasoner_id}`
                : (rootNodeForStatus?.reasoner_id ?? "run"));
            const runIdForNotif = runId ?? "";

            const handlePause = async () => {
              if (!rootExecId) return;
              setLifecycleBusy("pause");
              try {
                await pauseMutation.mutateAsync(rootExecId);
                showRunNotification({
                  type: "success",
                  eventKind: "pause",
                  title: "Paused",
                  message: `${runLabelForNotif} is now paused. In-flight steps will finish; no new steps will start until you resume.`,
                  runId: runIdForNotif,
                  runLabel: runLabelForNotif,
                });
              } catch (err) {
                showRunNotification({
                  type: "error",
                  eventKind: "error",
                  title: "Pause failed",
                  message:
                    err instanceof Error ? err.message : "Unable to pause run.",
                  runId: runIdForNotif,
                  runLabel: runLabelForNotif,
                });
              } finally {
                setLifecycleBusy(null);
              }
            };

            const handleResume = async () => {
              if (!rootExecId) return;
              setLifecycleBusy("resume");
              try {
                await resumeMutation.mutateAsync(rootExecId);
                showRunNotification({
                  type: "success",
                  eventKind: "resume",
                  title: "Resumed",
                  message: `${runLabelForNotif} is running again.`,
                  runId: runIdForNotif,
                  runLabel: runLabelForNotif,
                });
              } catch (err) {
                showRunNotification({
                  type: "error",
                  eventKind: "error",
                  title: "Resume failed",
                  message:
                    err instanceof Error
                      ? err.message
                      : "Unable to resume run.",
                  runId: runIdForNotif,
                  runLabel: runLabelForNotif,
                });
              } finally {
                setLifecycleBusy(null);
              }
            };

            return (
              <>
                {showPause ? (
                  <Button
                    variant="ghost"
                    size="sm"
                    className="gap-1.5"
                    aria-disabled={(busy) || undefined}
                    onClick={handlePause}
                  >
                    {lifecycleBusy === "pause" ? (
                      <Activity className="size-3.5 animate-spin" aria-hidden />
                    ) : (
                      <PauseCircle className="size-3.5" aria-hidden />
                    )}
                    Pause
                  </Button>
                ) : null}
                {showResume ? (
                  <Button
                    variant="ghost"
                    size="sm"
                    className="gap-1.5"
                    aria-disabled={(busy) || undefined}
                    onClick={handleResume}
                  >
                    {lifecycleBusy === "resume" ? (
                      <Activity className="size-3.5 animate-spin" aria-hidden />
                    ) : (
                      <Play className="size-3.5" aria-hidden />
                    )}
                    Resume
                  </Button>
                ) : null}
                {showCancel ? (
                  <Button
                    variant="destructive"
                    size="sm"
                    className="gap-1.5"
                    aria-disabled={(busy) || undefined}
                    onClick={() => setCancelDialogOpen(true)}
                  >
                    {lifecycleBusy === "cancel" ? (
                      <Activity className="size-3.5 animate-spin" aria-hidden />
                    ) : (
                      <XCircle className="size-3.5" aria-hidden />
                    )}
                    Cancel
                  </Button>
                ) : null}

                <AlertDialog
                  open={cancelDialogOpen}
                  onOpenChange={setCancelDialogOpen}
                >
                  <AlertDialogContent>
                    <AlertDialogHeader>
                      <AlertDialogTitle>
                        {CANCEL_RUN_COPY.title(1)}
                      </AlertDialogTitle>
                      <AlertDialogDescription>
                        {CANCEL_RUN_COPY.description}
                      </AlertDialogDescription>
                    </AlertDialogHeader>
                    <AlertDialogFooter>
                      <AlertDialogCancel disabled={busy}>
                        {CANCEL_RUN_COPY.keepLabel}
                      </AlertDialogCancel>
                      <AlertDialogAction
                        disabled={busy}
                        className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
                        onClick={async () => {
                          if (!runId) return;
                          setCancelDialogOpen(false);
                          setLifecycleBusy("cancel");
                          try {
                            const result = await cancelTreeMutation.mutateAsync(
                              {
                                workflowId: runId,
                                reason: "user clicked cancel",
                              },
                            );
                            showRunNotification({
                              type: "success",
                              eventKind: "cancel",
                              title: "Cancelled",
                              message:
                                result.cancelled_count > 0
                                  ? `${runLabelForNotif}: ${result.cancelled_count} ${result.cancelled_count === 1 ? "step" : "steps"} cancelled. In-flight work will finish and be discarded.`
                                  : `${runLabelForNotif}: nothing left to cancel.`,
                              runId: runIdForNotif,
                              runLabel: runLabelForNotif,
                            });
                          } catch (err) {
                            showRunNotification({
                              type: "error",
                              eventKind: "error",
                              title: "Cancel failed",
                              message:
                                err instanceof Error
                                  ? err.message
                                  : "Unable to cancel run.",
                              runId: runIdForNotif,
                              runLabel: runLabelForNotif,
                            });
                          } finally {
                            setLifecycleBusy(null);
                          }
                        }}
                      >
                        {CANCEL_RUN_COPY.confirmLabel(1)}
                      </AlertDialogAction>
                    </AlertDialogFooter>
                  </AlertDialogContent>
                </AlertDialog>
              </>
            );
          })()}
        </div>
        </div>

        <div className="flex min-w-0 flex-col gap-1.5 sm:flex-row sm:flex-wrap sm:items-center sm:gap-x-3 sm:gap-y-1">
          <div className="af-meta min-w-0 flex-1 gap-x-3">
            {/* Status, size and time as glyphs and chips, each said once (owner, 2026-12-04: no run-on line). */}
            <StatusChip status={runStatus} blocked={blocked.length} />
            {/* The run's status is what its root reported; calls the access layer stopped are said beside it. */}
            {blocked.length ? (
              <button
                type="button"
                className="rounded-full focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                onClick={() => selectStep(blocked[0].callerId)}
                title="Show the first blocked call"
              >
                <BlockedChip refusals={blocked} />
              </button>
            ) : null}
            {rootReasonerNote ? <span translate="no">{rootReasonerNote}</span> : null}
            <IconCount icon={ListTree} count={callCount} noun="call" className="text-meta" />
            {model && model.agents.length > 0 ? (
              <span className="inline-flex items-center gap-1.5" title={model.agents.join(", ")}>
                <span className="flex -space-x-1" aria-hidden>
                  {model.agents.slice(0, 5).map((a) => (
                    <NodeAvatar key={a} id={a} size="xs" className="rounded-[6px] ring-2 ring-background" />
                  ))}
                </span>
                <span className="af-figure">
                  {model.agents.length === 1 ? model.agents[0] : `${model.agents.length} agent nodes`}
                </span>
              </span>
            ) : null}
            {model ? (
              <span className="inline-flex items-center gap-1" title="Run duration">
                <Timer aria-hidden className="size-3.5" />
                <span className="af-figure">{formatDuration(model.endMs - model.startMs)}</span>
              </span>
            ) : null}
            {startedLabel ? (
              <span className="inline-flex items-center gap-1" title="Started">
                <CalendarClock aria-hidden className="size-3.5" />
                <span className="af-figure">{startedLabel}</span>
              </span>
            ) : null}
            {sessionTrim ? (
              <>
                <span className="af-sep" aria-hidden>·</span>
                <span className="font-mono text-meta" title={`Session ${sessionTrim}`}>
                  Session {truncateEnd(sessionTrim, 20)}
                </span>
              </>
            ) : null}
            {actorTrim ? (
              <>
                <span className="af-sep" aria-hidden>·</span>
                <span className="font-mono text-meta" title={actorTrim}>
                  Actor {truncateEnd(actorTrim, 20)}
                </span>
              </>
            ) : null}
          </div>
          <div className="-ml-1.5 flex min-w-0 flex-wrap items-center gap-x-1 sm:shrink-0">
            {runId ? (
              <CopyIdentifierChip label="Run" value={runId} tooltip="Copy run ID" idTailVisible={6} />
            ) : null}
            {workflowId && workflowId !== runId ? (
              <CopyIdentifierChip label="Flow" value={workflowId} tooltip="Copy workflow ID" />
            ) : null}
            <CopyIdentifierChip
              label="Identity"
              value={serverWorkflowIssuerDid}
              tooltip="Copy workflow issuer DID"
              noValueMessage="No issuer DID"
              noValueTitle="Verifiable credentials disabled or issuer DID not yet issued"
              idTailVisible={8}
            />
          </div>
        </div>

        {cause ? <RunCauseLine cause={cause} onJump={selectStep} /> : null}
        <VCChainVerifiabilityWarning chain={vcChain} />
      </header>

      <Dialog
        open={forkDialogOpen}
        onOpenChange={(open) => {
          setForkDialogOpen(open);
          if (!open) setForkExecutionId(null);
        }}
      >
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Fork with changes</DialogTitle>
          </DialogHeader>
          <div className="space-y-3">
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-muted-foreground">
                Reuse mode
              </label>
              <Select
                value={forkReuse}
                onValueChange={(value) =>
                  setForkReuse(
                    value as "succeeded-before" | "all-succeeded" | "none",
                  )
                }
              >
                <SelectTrigger className="h-9">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="succeeded-before">
                    Reuse previous work
                  </SelectItem>
                  <SelectItem value="all-succeeded">
                    Reuse all matches
                  </SelectItem>
                  <SelectItem value="none">Fresh run</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-muted-foreground">
                Model override
              </label>
              <Input
                value={forkModel}
                onChange={(event) => setForkModel(event.target.value)}
                placeholder="openrouter/openai/gpt-oss-120b"
              />
            </div>
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-muted-foreground">
                Reason
              </label>
              <Input
                value={forkReason}
                onChange={(event) => setForkReason(event.target.value)}
                placeholder="Compare model behavior"
              />
            </div>
          </div>
          <DialogFooter>
            <Button
              variant="outline"
              onClick={() => {
                setForkDialogOpen(false);
                setForkExecutionId(null);
              }}
              aria-disabled={(lifecycleBusy === "fork") || undefined}
            >
              Cancel
            </Button>
            <Button
              onClick={() => void handleStartFork()}
              aria-disabled={(lifecycleBusy === "fork") || undefined}
            >
              {lifecycleBusy === "fork" ? (
                <Activity
                  className="mr-1.5 size-3.5 animate-spin"
                  aria-hidden
                />
              ) : (
                <GitBranch className="mr-1.5 size-3.5" aria-hidden />
              )}
              Start fork
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Cancellation / pause registered strip — shown when the root
          execution is cancelled or paused by the user but at least one
          child is still reporting 'running'. This is the honest depiction
          of the backend semantics: the control plane flipped the root's
          status immediately but in-flight HTTP calls to agent workers
          cannot be killed mid-dispatch and will finish naturally. */}
      {(() => {
        const rootNodeForStrip =
          dag.timeline.find((n) => n.workflow_depth === 0) ?? dag.timeline[0];
        const rootStatus = normalizeExecutionStatus(rootNodeForStrip?.status);
        if (rootStatus !== "cancelled" && rootStatus !== "paused") return null;
        const stillRunning = dag.timeline.filter(
          (n) => normalizeExecutionStatus(n.status) === "running",
        ).length;
        if (stillRunning === 0) return null;
        const verb = rootStatus === "cancelled" ? "Cancellation" : "Pause";
        return (
          <div
            role="status"
            className="mb-3 flex items-start gap-2.5 rounded-md border border-border/60 bg-muted/40 px-3 py-2 text-xs text-muted-foreground"
          >
            <Info
              className="mt-0.5 size-3.5 shrink-0 text-muted-foreground"
              aria-hidden
            />
            <p className="leading-snug">
              <span className="font-medium text-foreground">
                {verb} registered
              </span>{" "}
              — {stillRunning} node{stillRunning === 1 ? "" : "s"} still
              finishing the current step. No new nodes will start
              {rootStatus === "cancelled"
                ? "; their output will be discarded."
                : " until you resume."}
            </p>
          </div>
        );
      })()}

      {/* Nodes + webhooks — run-level strip with empty states. In the redesign the
          agent nodes are named on the call tree itself, and webhooks show only when
          the run has any. */}
      {dag.trigger || (dag.webhook_summary?.steps_with_webhook ?? 0) || (dag.webhook_failures?.length ?? 0) ? (
      <TooltipProvider delayDuration={280}>
        <div className="mb-3 grid min-w-0 shrink-0 gap-3 sm:grid-cols-2">
          <RunContextWebhooksCard
            trigger={dag.trigger}
            summary={dag.webhook_summary ?? ZERO_WEBHOOK_SUMMARY}
            failures={dag.webhook_failures ?? []}
            onSelectStep={selectStep}
            onRefetchDag={() => {
              void queryClient.invalidateQueries({
                queryKey: ["run-dag", runId],
              });
              void queryClient.invalidateQueries({ queryKey: ["step-detail"] });
            }}
          />
        </div>
      </TooltipProvider>
      ) : null}

      {!model ? (
        <p className="p-4 text-body text-muted-foreground">This run has no calls yet.</p>
      ) : isSingleStep ? (
        <section aria-label="The run's one call" className="af-rail flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden !p-0">
          <CallDetail
            model={model}
            node={model.root}
            relatedNodeIds={participants.ids}
            onSelect={selectStep}
            actions={callActions}
            refusals={refusals?.get(model.root.id) ?? null}
            errorAbove={model.root.id === errorAboveId}
            onShowError={showRunError}
          />
        </section>
      ) : (
        <RunCallsView
          dag={dag}
          model={model}
          selectedId={selectedStepId}
          onSelect={selectStep}
          relatedNodeIds={participants.ids}
          actions={callActions}
          searchRef={searchRef}
          refusals={refusals}
          errorAboveId={errorAboveId}
          onShowError={showRunError}
          graphActions={{
            onRestartWorkflowFromNode: (n) => void handleRestartWorkflowFromNode(n),
            onRerunNodeOnly: (n) => void handleRerunNodeOnly(n),
            onForkFromNode: (id) => {
              setForkExecutionId(id);
              setForkDialogOpen(true);
            },
          }}
        />
      )}
    </div>
  );
}
