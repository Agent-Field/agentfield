import { useMemo, useState, type ReactNode } from "react";
import { Tag } from "lucide-react";
import { AskCard } from "@/components/kit/Kit";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useErrorNotification, useNotifications, useSuccessNotification } from "@/components/ui/notification";
import * as tagApprovalApi from "@/services/tagApprovalApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import type { AccessPolicy } from "@/services/accessPoliciesApi";
import { formatRelativeTime } from "@/utils/dateFormat";
import { ApproveWithContextDialog } from "./ApproveWithContextDialog";
import { approvalEffect, componentsText, describeLimits, listText, type EffectEntry } from "./accessModel";
import { FnChips, LimitChips } from "./RuleParts";
import { AnyAgentAvatar, NodeAvatar, NodeName } from "@/components/kit/NodeAvatar";

/** How many waiting agents get a full card; the rest are one-line rows under them. */
const CARD_LIMIT = 3;

export interface PendingApprovalsProps {
  pending: AgentTagSummary[];
  agents: AgentTagSummary[];
  policies: AccessPolicy[];
  /** Rules loaded, so the consequence can be read. */
  rulesKnown: boolean;
  /** Why rules aren't known, shown in place of the consequence. */
  rulesNote?: string;
  canAdmin: boolean;
  onNeedToken: (reason: string) => void;
  onChanged: () => void;
}

function entryParts(e: EffectEntry): { fns: string[] | null; limits: string[] } {
  const v = e.verdict;
  const rules = v.kind === "all" ? [v.rule] : v.kind === "some" ? v.rules : [];
  const fns = v.kind === "some" && !v.functions.includes("*") ? v.functions : null;
  return { fns, limits: rules.flatMap(describeLimits) };
}

function entryText(e: EffectEntry): string {
  const { fns, limits } = entryParts(e);
  return [fns ? listText(fns, "or") : "anything", ...limits].join(" · ");
}

/** Who an approval connects, as faces with the functions and limits each pair may use. */
function EffectList({ entries, empty }: { entries: EffectEntry[]; empty: string }) {
  const named = entries.filter((e) => !e.viaAny);
  const open = entries.filter((e) => e.viaAny);
  if (!entries.length) return <span className="text-muted-foreground">{empty}</span>;
  return (
    <span className="flex min-w-0 flex-col gap-1">
      {named.map((e) => {
        const { fns, limits } = entryParts(e);
        return (
          <span key={e.agent} className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1" title={`${e.agent}: ${entryText(e)}`}>
            <NodeName id={e.agent} size="sm" className="font-medium" />
            <FnChips fns={fns} all="Any function" />
            <LimitChips limits={limits} />
          </span>
        );
      })}
      {open.length ? (
        <span className="flex min-w-0 items-center gap-2 text-muted-foreground" title={open.map((e) => `${e.agent}: ${entryText(e)}`).join("\n")}>
          <span className="flex shrink-0 items-center -space-x-1" aria-hidden>
            <AnyAgentAvatar size="sm" className="ring-2 ring-background" />
            {open.slice(0, 4).map((e) => (
              <NodeAvatar key={e.agent} id={e.agent} size="sm" className="rounded-[7px] ring-2 ring-background" />
            ))}
          </span>
          <span className="truncate">
            {named.length ? "+" : ""}
            {open.length} through any-agent rules
          </span>
        </span>
      ) : null}
    </span>
  );
}

export function PendingApprovals({ pending, agents, policies, rulesKnown, rulesNote, canAdmin, onNeedToken, onChanged }: PendingApprovalsProps) {
  const showSuccess = useSuccessNotification();
  const showError = useErrorNotification();
  const { addNotification } = useNotifications();
  const [busy, setBusy] = useState<string | null>(null);
  const [choose, setChoose] = useState<AgentTagSummary | null>(null);
  const [reject, setReject] = useState<AgentTagSummary | null>(null);
  const [rejectReason, setRejectReason] = useState("");
  const [bulkOpen, setBulkOpen] = useState(false);

  const ordered = useMemo(
    () => [...pending].sort((a, b) => new Date(a.registered_at).getTime() - new Date(b.registered_at).getTime()),
    [pending],
  );

  const guard = (verb: string, agent: string, run: () => void) => {
    if (!canAdmin) {
      onNeedToken(`${verb} ${agent} needs the admin token.`);
      return;
    }
    run();
  };

  const undo = async (agentId: string) => {
    try {
      await tagApprovalApi.revokeAgentTags(agentId, "Undone right after approval");
      showSuccess(`${agentId} waits for approval again`);
    } catch (err) {
      showError(`Couldn't undo approval for ${agentId}`, err instanceof Error ? err.message : undefined);
    } finally {
      onChanged();
    }
  };

  const approve = async (agent: AgentTagSummary, tags: string[]) => {
    setBusy(agent.agent_id);
    try {
      await tagApprovalApi.approveAgentTags(agent.agent_id, { approved_tags: tags });
      // An Undo stays until dismissed: it should not vanish while someone reads it (WCAG 2.2.1).
      addNotification({
        type: "success",
        title: `${agent.agent_id} approved`,
        message: tags.length ? `Tags: ${tags.join(", ")}` : undefined,
        action: { label: "Undo", onClick: () => void undo(agent.agent_id) },
        persistent: true,
      });
      onChanged();
    } catch (err) {
      showError(`Couldn't approve ${agent.agent_id}`, err instanceof Error ? err.message : undefined);
      throw err;
    } finally {
      setBusy(null);
    }
  };

  const doReject = async () => {
    if (!reject) return;
    const id = reject.agent_id;
    setBusy(id);
    try {
      await tagApprovalApi.rejectAgentTags(id, { reason: rejectReason.trim() || undefined });
      showSuccess(`${id} rejected`);
      setReject(null);
      setRejectReason("");
      onChanged();
    } catch (err) {
      showError(`Couldn't reject ${id}`, err instanceof Error ? err.message : undefined);
    } finally {
      setBusy(null);
    }
  };

  const approveAll = async () => {
    setBulkOpen(false);
    for (const a of ordered) {
      try {
        await approve(a, a.proposed_tags ?? []);
      } catch {
        /* the error toast names the agent; keep going */
      }
    }
  };

  if (!ordered.length) return null;
  const cards = ordered.slice(0, CARD_LIMIT);
  const rest = ordered.slice(CARD_LIMIT);

  return (
    <section aria-label="Waiting for approval" className="flex flex-col gap-3">
      {ordered.length > 1 ? (
        <div className="flex min-h-8 items-center justify-between gap-3 px-2">
          <h2 className="af-section-title">
            {ordered.length} agents wait for approval
          </h2>
          <button
            type="button"
            className="af-btn"
            data-variant="quiet"
            data-size="sm"
            onClick={() => guard("Approving", `${ordered.length} agents`, () => setBulkOpen(true))}
          >
            Approve All…
          </button>
        </div>
      ) : (
        <h2 className="sr-only">Waiting for approval</h2>
      )}

      {cards.map((agent) => {
        const tags = agent.proposed_tags ?? [];
        const effect = approvalEffect(agent, tags, policies, agents);
        const comps = componentsText(agent.components);
        const working = busy === agent.agent_id;
        let body: ReactNode;
        if (!rulesKnown) {
          body = <p className="m-0 text-muted-foreground">{rulesNote ?? "Loading rules…"}</p>;
        } else {
          body = (
            <dl className="af-facts">
              <dt>Takes calls from</dt>
              <dd>
                <EffectList entries={effect.callers} empty="No agent. No rule lets anyone call it yet." />
              </dd>
              <dt>May call</dt>
              <dd>
                <EffectList entries={effect.calls} empty="No agent. No rule lets it call anyone yet." />
              </dd>
            </dl>
          );
        }
        return (
          <AskCard
            key={agent.agent_id}
            title={
              <span className="inline-flex min-w-0 items-center gap-2">
                <NodeAvatar id={agent.agent_id} size="md" health="waiting" />
                <span className="truncate">
                  Approve <span translate="no">{agent.agent_id}</span>?
                </span>
              </span>
            }
            when={<span title={new Date(agent.registered_at).toLocaleString()}>Asked {formatRelativeTime(agent.registered_at)}</span>}
            meta={
              <span className="inline-flex flex-wrap items-center gap-1.5" title="Approving lets it take part in calls; you can revoke it later.">
                {tags.length ? (
                  <>
                    <span className="sr-only">Asks for {tags.length === 1 ? "the tag" : "the tags"}</span>
                    {tags.map((t) => (
                      <span key={t} className="af-chip" data-size="sm" translate="no">
                        <Tag aria-hidden />
                        {t}
                      </span>
                    ))}
                  </>
                ) : (
                  "No tags asked"
                )}
                {comps ? <span>{comps}</span> : null}
                <span className="sr-only">. Approving lets it take part in calls; you can revoke it later.</span>
              </span>
            }
            actions={
              <>
                <button
                  type="button"
                  className="af-btn"
                  data-size="sm"
                  onClick={() =>
                    guard("Rejecting", agent.agent_id, () => {
                      setRejectReason("");
                      setReject(agent);
                    })
                  }
                >
                  Reject…
                </button>
                {tags.length > 1 ? (
                  <button type="button" className="af-btn" data-size="sm" onClick={() => guard("Approving", agent.agent_id, () => setChoose(agent))}>
                    Choose Tags…
                  </button>
                ) : null}
                <button
                  type="button"
                  className="af-btn"
                  data-variant="primary"
                  data-size="sm"
                  aria-disabled={working || undefined}
                  onClick={() => {
                    if (working) return;
                    guard("Approving", agent.agent_id, () => void approve(agent, tags).catch(() => {}));
                  }}
                >
                  {working ? "Approving…" : "Approve"}
                </button>
              </>
            }
          >
            {body}
          </AskCard>
        );
      })}

      {rest.length ? (
        <ul className="af-rows" aria-label="More agents waiting">
          {rest.map((agent) => (
            <li key={agent.agent_id} className="af-row !min-h-row-dense" style={{ gridTemplateColumns: "minmax(0,1fr) auto auto" }}>
              <span className="af-row-title flex min-w-0 items-center gap-2">
                <NodeName id={agent.agent_id} size="sm" health="waiting" />
                <span className="sr-only">asks for {listText(agent.proposed_tags ?? []) || "no tags"}</span>
                <span className="flex min-w-0 items-center gap-1 font-normal" aria-hidden>
                  {(agent.proposed_tags ?? []).length ? (
                    (agent.proposed_tags ?? []).map((t) => (
                      <span key={t} className="af-chip" data-size="sm" translate="no">
                        <Tag />
                        {t}
                      </span>
                    ))
                  ) : (
                    <span className="af-row-sub">No tags asked</span>
                  )}
                </span>
              </span>
              <span className="af-row-end">{formatRelativeTime(agent.registered_at)}</span>
              <button type="button" className="af-btn" data-size="sm" onClick={() => guard("Approving", agent.agent_id, () => setChoose(agent))}>
                Review…
              </button>
            </li>
          ))}
        </ul>
      ) : null}

      <ApproveWithContextDialog
        agent={choose}
        policies={policies}
        agents={agents}
        onApprove={(id, tags) => approve(choose ?? ordered.find((a) => a.agent_id === id)!, tags)}
        onOpenChange={(o) => !o && setChoose(null)}
      />

      <Dialog open={!!reject} onOpenChange={(o) => !o && setReject(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>
              Reject <span translate="no">{reject?.agent_id}</span>?
            </DialogTitle>
            <DialogDescription>
              It goes offline and takes no calls until it registers again. This can't be undone here.
            </DialogDescription>
          </DialogHeader>
          <div className="flex flex-col gap-1.5">
            <label htmlFor="reject-reason" className="af-label">
              Reason (optional)
            </label>
            <Input id="reject-reason" value={rejectReason} onChange={(e) => setRejectReason(e.target.value)} placeholder="Shown in the audit log" />
          </div>
          <DialogFooter>
            <button type="button" className="af-btn" onClick={() => setReject(null)}>
              Cancel
            </button>
            <button
              type="button"
              className="af-btn !bg-destructive !text-destructive-foreground hover:!bg-destructive/90"
              aria-disabled={busy === reject?.agent_id || undefined}
              onClick={() => busy !== reject?.agent_id && void doReject()}
            >
              {busy === reject?.agent_id ? "Rejecting…" : "Reject"}
            </button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={bulkOpen} onOpenChange={setBulkOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Approve {ordered.length} agents?</DialogTitle>
            <DialogDescription>Each gets every tag it asked for. You can revoke any of them later.</DialogDescription>
          </DialogHeader>
          <ul className="m-0 flex list-none flex-col gap-1 p-0 text-body">
            {ordered.map((a) => (
              <li key={a.agent_id}>
                <span className="font-medium">{a.agent_id}</span>{" "}
                <span className="text-muted-foreground">{listText(a.proposed_tags ?? []) || "no tags"}</span>
              </li>
            ))}
          </ul>
          <DialogFooter>
            <button type="button" className="af-btn" onClick={() => setBulkOpen(false)}>
              Cancel
            </button>
            <button type="button" className="af-btn" data-variant="primary" onClick={() => void approveAll()}>
              Approve {ordered.length}
            </button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  );
}
