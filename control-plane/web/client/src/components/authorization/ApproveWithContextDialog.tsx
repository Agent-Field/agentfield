import { useEffect, useMemo, useState } from "react";
import { Check } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import type { AccessPolicy } from "../../services/accessPoliciesApi";
import type { AgentTagSummary } from "../../services/tagApprovalApi";
import { approvalEffect, describeLimits, listText, verdictFunctions, type EffectEntry } from "./accessModel";

interface ApproveWithContextDialogProps {
  agent: AgentTagSummary | null;
  policies: AccessPolicy[];
  /** Every agent, so the dialog can say who could call it with the chosen tags. */
  agents?: AgentTagSummary[];
  onApprove: (agentId: string, selectedTags: string[]) => Promise<void>;
  onOpenChange: (open: boolean) => void;
}

function Effect({ label, entries }: { label: string; entries: EffectEntry[] }) {
  const named = entries.filter((e) => !e.viaAny);
  const open = entries.length - named.length;
  return (
    <>
      <dt>{label}</dt>
      <dd>
        {named.length ? (
          named.map((e) => {
            const v = e.verdict;
            const rules = v.kind === "all" ? [v.rule] : v.kind === "some" ? v.rules : [];
            const limits = rules.flatMap(describeLimits);
            return (
              <span key={e.agent} className="block">
                <span className="font-medium">{e.agent}</span>{" "}
                <span className="text-muted-foreground">
                  {verdictFunctions(v)}
                  {limits.length ? ` · ${listText(limits)}` : ""}
                </span>
              </span>
            );
          })
        ) : (
          <span className="text-muted-foreground">No agent through a rule that names these tags</span>
        )}
        {open ? <span className="block text-muted-foreground">Also {open} {open === 1 ? "agent" : "agents"} through rules open to any agent</span> : null}
      </dd>
    </>
  );
}

/** Approve some of the tags an agent asked for, seeing what each choice opens before it is granted. */
export function ApproveWithContextDialog({ agent, policies, agents = [], onApprove, onOpenChange }: ApproveWithContextDialogProps) {
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const asked = agent?.proposed_tags ?? [];
  const hasTags = asked.length > 0;

  useEffect(() => {
    if (agent) setSelectedTags([...(agent.proposed_tags || [])]);
  }, [agent]);

  const effect = useMemo(() => (agent ? approvalEffect(agent, selectedTags, policies, agents) : null), [agent, selectedTags, policies, agents]);
  const none = hasTags && selectedTags.length === 0;

  const toggle = (tag: string) => setSelectedTags((prev) => (prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]));

  const submit = async () => {
    if (!agent || none || loading) return;
    try {
      setLoading(true);
      await onApprove(agent.agent_id, selectedTags);
      onOpenChange(false);
    } catch {
      /* the caller's toast says what failed; the dialog stays open */
    } finally {
      setLoading(false);
    }
  };

  return (
    <Dialog open={!!agent} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>
            Approve <span translate="no">{agent?.agent_id}</span>
          </DialogTitle>
          <DialogDescription>
            {hasTags ? "Grant the tags it needs. Rules match calls by these tags." : "It registered without asking for tags. Approving lets it run with none."}
          </DialogDescription>
        </DialogHeader>
        {hasTags ? (
          <fieldset className="m-0 flex flex-col gap-2 border-0 p-0">
            <legend className="af-label mb-2">Tags</legend>
            <div className="flex flex-wrap gap-1.5">
              {asked.map((tag) => {
                const on = selectedTags.includes(tag);
                return (
                  <button
                    key={tag}
                    type="button"
                    role="checkbox"
                    aria-checked={on}
                    onClick={() => toggle(tag)}
                    className={cn("af-chip cursor-pointer", on ? "bg-press text-foreground" : "text-muted-foreground")}
                  >
                    {on ? <Check aria-hidden /> : null}
                    {tag}
                  </button>
                );
              })}
            </div>
          </fieldset>
        ) : null}
        {hasTags && effect && !none ? (
          <div className="flex flex-col gap-2">
            <p className="af-label m-0">Once approved</p>
            <dl className="af-facts">
              <Effect label="Takes calls from" entries={effect.callers} />
              <Effect label="May call" entries={effect.calls} />
            </dl>
          </div>
        ) : null}
        <DialogFooter>
          <button type="button" className="af-btn" onClick={() => onOpenChange(false)}>
            Cancel
          </button>
          <button
            type="button"
            className="af-btn"
            data-variant="primary"
            aria-disabled={none || loading || undefined}
            title={none ? "Pick at least one tag" : undefined}
            onClick={() => void submit()}
          >
            {loading ? "Approving…" : hasTags ? `Approve ${selectedTags.length} of ${asked.length} ${asked.length === 1 ? "Tag" : "Tags"}` : "Approve"}
          </button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
