import { useMemo, useState, type ReactNode } from "react";
import { Pencil, Plus, Tag, Trash2 } from "lucide-react";
import { EmptyState, ErrorState, SkelRows } from "@/components/kit/Kit";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useErrorNotification, useSuccessNotification } from "@/components/ui/notification";
import * as policiesApi from "@/services/accessPoliciesApi";
import type { AccessPolicy, AccessPolicyRequest } from "@/services/accessPoliciesApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import { cn } from "@/lib/utils";
import { PolicyFormDialog } from "./PolicyFormDialog";
import { groupByTarget, listText, ruleText, type RuleGroup, type RuleSentence } from "./accessModel";
import { FnChips, LimitChips, PartyFaces, VerdictGlyph, WaitsChip } from "./RuleParts";
import { AnyAgentAvatar } from "@/components/kit/NodeAvatar";

/**
 * One rule as parts, about the group's target: who calls (faces), allow or refuse (a glyph), which functions (chips),
 * when (limit chips). `withTarget` adds the target's faces after the glyph, for a rule shown outside its group.
 */
export function RuleParts({ r, otherwise, withTarget }: { r: RuleSentence; otherwise?: boolean; withTarget?: boolean }) {
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1" aria-hidden>
      {otherwise ? <span className="text-meta text-muted-foreground">Otherwise</span> : null}
      <PartyFaces party={r.callers} className="min-w-0 max-w-[16rem]" />
      <VerdictGlyph allow={r.allow} />
      {withTarget ? <PartyFaces party={r.targets} className="min-w-0 max-w-[16rem]" /> : null}
      <FnChips fns={r.functions} except={r.except} all={r.allow ? "Any function" : "Anything"} />
      <LimitChips limits={r.limits} />
      {r.callers.waiting.length && !r.callers.agents.length ? <WaitsChip /> : null}
    </span>
  );
}

function matches(r: RuleSentence, q: string) {
  const p = r.policy;
  const hay = [
    ruleText(r),
    p.name,
    p.description ?? "",
    p.action,
    p.action === "deny" ? "deny refuse may not" : "allow",
    ...p.caller_tags,
    ...p.target_tags,
    ...(p.allow_functions ?? []),
    ...(p.deny_functions ?? []),
    ...r.callers.agents,
    ...r.targets.agents,
  ]
    .join(" ")
    .toLowerCase();
  return q
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean)
    .every((w) => hay.includes(w));
}

export interface RuleListProps {
  policies: AccessPolicy[];
  agents: AgentTagSummary[];
  loading: boolean;
  error: Error | null;
  /** The server needs the token and the browser has none, so rules can't be read. */
  needsToken: boolean;
  canAdmin: boolean;
  query: string;
  onNeedToken: (reason: string) => void;
  onRetry: () => void;
  onChanged: () => void;
}

export function RuleList({ policies, agents, loading, error, needsToken, canAdmin, query, onNeedToken, onRetry, onChanged }: RuleListProps) {
  const showSuccess = useSuccessNotification();
  const showError = useErrorNotification();
  const [formOpen, setFormOpen] = useState(false);
  const [edit, setEdit] = useState<AccessPolicy | null>(null);
  const [del, setDel] = useState<AccessPolicy | null>(null);
  const [deleting, setDeleting] = useState(false);

  const groups = useMemo(() => {
    const all = groupByTarget(policies, agents);
    if (!query.trim()) return all;
    return all
      .map((g) => ({ ...g, rules: g.label.toLowerCase().includes(query.toLowerCase()) ? g.rules : g.rules.filter((r) => matches(r, query)) }))
      .filter((g) => g.rules.length);
  }, [policies, agents, query]);
  const shown = groups.reduce((n, g) => n + g.rules.length, 0);

  const save = async (req: AccessPolicyRequest, editId?: number) => {
    try {
      if (editId) {
        await policiesApi.updatePolicy(editId, req);
        showSuccess("Rule saved", req.name);
      } else {
        await policiesApi.createPolicy(req);
        showSuccess("Rule added", req.name);
      }
      onChanged();
    } catch (err) {
      showError("Couldn't save the rule", err instanceof Error ? err.message : undefined);
      throw err;
    }
  };

  const remove = async () => {
    if (!del) return;
    setDeleting(true);
    try {
      await policiesApi.deletePolicy(del.id);
      showSuccess("Rule deleted", del.name);
      setDel(null);
      onChanged();
    } catch (err) {
      showError("Couldn't delete the rule", err instanceof Error ? err.message : undefined);
    } finally {
      setDeleting(false);
    }
  };

  const guard = (reason: string, run: () => void) => (canAdmin ? run() : onNeedToken(reason));

  let body: ReactNode;
  if (needsToken) {
    body = (
      <EmptyState
        title="Rules need the admin token"
        action={
          <button type="button" className="af-btn" data-variant="quiet" onClick={() => onNeedToken("")}>
            Add Admin Token
          </button>
        }
      >
        This server shows its rules only to admins. Agents and their tags below still load without it.
      </EmptyState>
    );
  } else if (error) {
    body = <ErrorState title="Couldn't load rules" reason={error.message} onRetry={onRetry} />;
  } else if (loading) {
    body = <SkelRows count={4} label="Loading rules" />;
  } else if (!policies.length) {
    body = (
      <EmptyState
        title="No rules yet"
        action={
          <button type="button" className="af-btn" data-variant="primary" onClick={() => guard("Adding a rule needs the admin token.", () => { setEdit(null); setFormOpen(true); })}>
            New Rule
          </button>
        }
      >
        A rule says which agents may call which, by their tags: "orchestrator may call pricing".
      </EmptyState>
    );
  } else if (!groups.length) {
    body = <EmptyState title={`No rule matches "${query}"`}>Try an agent name, a tag or a function.</EmptyState>;
  } else {
    body = (
      <div className="flex flex-col gap-3">
        {groups.map((g) => (
          <RuleGroupBlock
            key={g.key}
            group={g}
            showTags={groups.filter((x) => x.label === g.label).length > 1}
            onEdit={(p) => guard("Editing a rule needs the admin token.", () => { setEdit(p); setFormOpen(true); })}
            onDelete={(p) => guard("Deleting a rule needs the admin token.", () => setDel(p))}
          />
        ))}
      </div>
    );
  }

  const heading = (
    <div className="flex min-h-8 items-center justify-between gap-3 px-2">
      <h2 className="af-section-title flex items-baseline gap-2">
        Rules
        {!needsToken && policies.length ? (
          <span className="af-figure text-meta font-normal text-muted-foreground">
            {query.trim() ? `${shown} of ${policies.length}` : policies.length}
          </span>
        ) : null}
      </h2>
      {!needsToken && policies.length ? (
        <button type="button" className="af-btn" data-size="sm" onClick={() => guard("Adding a rule needs the admin token.", () => { setEdit(null); setFormOpen(true); })}>
          <Plus aria-hidden />
          New Rule
        </button>
      ) : null}
    </div>
  );

  return (
    <section aria-label="Rules" className="flex min-w-0 flex-col gap-2">
      {heading}
      {!needsToken && policies.length ? (
        <p className="m-0 px-2 text-meta text-muted-foreground">
          By the agent called. First rule that fits decides.
        </p>
      ) : null}
      {body}
      <PolicyFormDialog open={formOpen} onOpenChange={setFormOpen} editPolicy={edit} onSave={save} />
      <Dialog open={!!del} onOpenChange={(o) => !o && setDel(null)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Delete "{del?.name}"?</DialogTitle>
            <DialogDescription>
              Calls it covered fall to the next rule right away. This can't be undone.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <button type="button" className="af-btn" onClick={() => setDel(null)}>
              Cancel
            </button>
            <button
              type="button"
              className="af-btn !bg-destructive !text-destructive-foreground hover:!bg-destructive/90"
              aria-disabled={deleting || undefined}
              onClick={() => !deleting && void remove()}
            >
              {deleting ? "Deleting…" : "Delete Rule"}
            </button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  );
}

export function RuleGroupBlock({
  group,
  showTags,
  onEdit,
  onDelete,
}: {
  group: RuleGroup;
  /** Another group calls the same agent through a different tag: name the tag so the two read apart. */
  showTags?: boolean;
  onEdit: (p: AccessPolicy) => void;
  onDelete: (p: AccessPolicy) => void;
}) {
  const tagNote = group.key !== "*" && (group.label !== listText(group.tags) || showTags) ? group.tags : null;
  return (
    <div className="grid min-w-0 gap-x-6 gap-y-0.5 lg:grid-cols-[minmax(0,13rem)_minmax(0,1fr)]" role="group" aria-label={`Calls to ${group.key === "*" ? "any agent" : group.label}`}>
      <h3 className="m-0 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 px-2 pb-1 text-body font-semibold text-foreground lg:flex-col lg:items-start lg:pb-0 lg:pt-1.5">
        <span className="sr-only">Calls to </span>
        {group.key === "*" ? (
          <span className="inline-flex items-center gap-1.5">
            <AnyAgentAvatar size="md" />
            Any agent
          </span>
        ) : (
          <PartyFaces party={group.rules[0].targets} className="max-w-full" />
        )}
        {tagNote || group.waiting ? (
          <span className="flex flex-wrap items-center gap-1 font-normal">
            {tagNote?.map((t) => (
              <span key={t} className="af-chip" data-size="sm" translate="no" title={`Rules for tag ${t}`}>
                <Tag aria-hidden />
                {t}
              </span>
            ))}
            {group.waiting ? <WaitsChip /> : null}
          </span>
        ) : null}
      </h3>
      <ul className="af-rows">
        {group.rules.map((r, i) => {
          const otherwise = !r.allow && r.callers.any && !r.functions && group.rules.slice(0, i).some((x) => x.allow);
          return (
            <li
              key={r.policy.id}
              className="af-row group/rule max-sm:py-2"
              data-hover
              style={{ gridTemplateColumns: "minmax(0,1fr) minmax(0,auto) auto" }}
              title={`${ruleText(r)}\n${r.policy.name} · priority ${r.policy.priority}${r.policy.description ? `\n${r.policy.description}` : ""}`}
            >
              <span className={cn("min-w-0", !r.policy.enabled && "opacity-60")}>
                <RuleParts r={r} otherwise={otherwise} />
                <span className="sr-only">
                  {otherwise ? "Otherwise, " : ""}
                  {ruleText(r)}. Rule: {r.policy.name}. Priority {r.policy.priority}.
                </span>
              </span>
              <span className="af-row-end hidden max-w-xs truncate sm:block" aria-hidden>
                {r.policy.enabled ? r.policy.name : `Off · ${r.policy.name}`}
              </span>
              <span className="flex items-center gap-0.5 opacity-0 transition-opacity duration-fill ease-lang group-hover/rule:opacity-100 group-focus-within/rule:opacity-100 [@media(hover:none)]:opacity-100">
                <button type="button" className="af-icon-btn size-7" aria-label={`Edit rule: ${r.policy.name}`} onClick={() => onEdit(r.policy)}>
                  <Pencil aria-hidden className="size-3.5" />
                </button>
                <button type="button" className="af-icon-btn size-7" aria-label={`Delete rule: ${r.policy.name}`} onClick={() => onDelete(r.policy)}>
                  <Trash2 aria-hidden className="size-3.5" />
                </button>
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
