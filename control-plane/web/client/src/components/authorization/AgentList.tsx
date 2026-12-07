import { useMemo, useState } from "react";
import { Ban, CircleHelp, Hourglass, LoaderCircle, PowerOff, Tag, TriangleAlert, type LucideIcon } from "lucide-react";
import { NodeName } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import type { NodeHealthKey } from "@/utils/nodeHealth";
import { EmptyState, ErrorState, SkelRows } from "@/components/kit/Kit";
import { useErrorNotification, useSuccessNotification } from "@/components/ui/notification";
import * as tagApprovalApi from "@/services/tagApprovalApi";
import type { AgentTagSummary } from "@/services/tagApprovalApi";
import { getAgentTagRowStatus } from "@/lib/governanceUtils";
import { formatRelativeTime } from "@/utils/dateFormat";
import { RevokeDialog } from "./RevokeDialog";
import { componentsText, listText } from "./accessModel";

const sameTags = (a: string[], b: string[]) => a.length === b.length && [...a].sort().join("\0") === [...b].sort().join("\0");

/** "orchestrator" / "payments, refunds" / "granted payments of payments, refunds". */
const tagWord = (t: string[]) => `${t.length === 1 ? "tag" : "tags"} ${listText(t)}`;

/** The tags beside a name; nothing when the one tag is the name itself. */
function tagsText(a: AgentTagSummary) {
  const asked = a.proposed_tags ?? [];
  const granted = a.approved_tags ?? [];
  if (!granted.length && !asked.length) return "no tags";
  if (!granted.length) return `asked for ${listText(asked)}`;
  if (!asked.length || sameTags(asked, granted)) return granted.length === 1 && granted[0] === a.agent_id ? "" : tagWord(granted);
  return `${tagWord(granted)} (asked for ${listText(asked)})`;
}

/** The face beside the name: asleep when offline, failed when rejected, waiting while it asks. */
function faceOf(a: AgentTagSummary, status: string): NodeHealthKey | undefined {
  if (status === "pending_approval") return "waiting";
  if (a.lifecycle_status === "offline") return "offline";
  if (a.lifecycle_status === "rejected" || a.lifecycle_status === "degraded") return "degraded";
  return undefined;
}

/** Granted tags as chips; tags asked for and not yet granted in gold with an hourglass. */
function TagChips({ a }: { a: AgentTagSummary }) {
  const asked = a.proposed_tags ?? [];
  const granted = a.approved_tags ?? [];
  const waiting = asked.filter((t) => !granted.includes(t));
  const shown = granted.length === 1 && granted[0] === a.agent_id && !waiting.length ? [] : granted;
  if (!shown.length && !waiting.length) {
    return granted.length || asked.length ? null : <span className="af-row-sub font-normal">No tags</span>;
  }
  return (
    <span className="flex min-w-0 items-center gap-1 font-normal" aria-hidden>
      {shown.map((t) => (
        <span key={t} className="af-chip" data-size="sm" translate="no">
          <Tag />
          {t}
        </span>
      ))}
      {waiting.map((t) => (
        <span key={t} className="af-chip text-gold-ink" data-size="sm" translate="no" title={`Asked for ${t}; not granted`}>
          <Hourglass />
          {t}
        </span>
      ))}
    </span>
  );
}

const WORD_ICON: Record<string, LucideIcon> = { offline: PowerOff, rejected: Ban, degraded: TriangleAlert, starting: LoaderCircle };

const STATUS_WORD: Record<string, string> = { offline: "Offline", rejected: "Rejected", degraded: "Degraded", starting: "Starting" };

export function AgentList({
  agents,
  loading,
  error,
  query,
  canAdmin,
  onNeedToken,
  onRetry,
  onChanged,
  title = "Agent nodes",
}: {
  agents: AgentTagSummary[];
  loading: boolean;
  error: Error | null;
  query: string;
  canAdmin: boolean;
  onNeedToken: (reason: string) => void;
  onRetry: () => void;
  onChanged: () => void;
  title?: string;
}) {
  const showSuccess = useSuccessNotification();
  const showError = useErrorNotification();
  const [sort, setSort] = useState<"name" | "newest">("name");
  const [revoke, setRevoke] = useState<AgentTagSummary | null>(null);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? agents.filter((a) => [a.agent_id, ...(a.proposed_tags ?? []), ...(a.approved_tags ?? []), a.lifecycle_status].join(" ").toLowerCase().includes(q))
      : agents;
    return [...list].sort((a, b) =>
      sort === "name" ? a.agent_id.localeCompare(b.agent_id) : new Date(b.registered_at).getTime() - new Date(a.registered_at).getTime(),
    );
  }, [agents, query, sort]);

  const doRevoke = async (id: string, reason?: string) => {
    try {
      await tagApprovalApi.revokeAgentTags(id, reason);
      showSuccess(`${id} waits for approval again`, "Its tags were revoked.");
      onChanged();
    } catch (err) {
      showError(`Couldn't revoke ${id}`, err instanceof Error ? err.message : undefined);
      throw err;
    }
  };

  let body;
  if (error) body = <ErrorState title="Couldn't load agent nodes" reason={error.message} onRetry={onRetry} />;
  else if (loading) body = <SkelRows count={6} label="Loading agent nodes" />;
  else if (!agents.length)
    body = (
      <EmptyState title="No agent nodes yet">
        An agent node shows here when it registers with this control plane, with the tags it asks for.
      </EmptyState>
    );
  else if (!rows.length) body = <EmptyState title={`No agent node matches "${query}"`}>Try a name or a tag.</EmptyState>;
  else
    body = (
      <ul className="af-rows">
        {rows.map((a) => {
          const status = getAgentTagRowStatus(a);
          const word = status === "other" ? STATUS_WORD[a.lifecycle_status] ?? a.lifecycle_status : null;
          const comps = componentsText(a.components);
          const name = (
            <span className="af-row-title flex min-w-0 items-center gap-2">
              <NodeName id={a.agent_id} size="sm" health={faceOf(a, status)} />
              {tagsText(a) ? (
                <>
                  <span className="sr-only"> {tagsText(a)}</span>
                  <TagChips a={a} />
                </>
              ) : null}
            </span>
          );
          return (
            <li
              key={a.agent_id}
              className="af-row group/agent !min-h-row-dense"
              data-hover
              style={{ gridTemplateColumns: "minmax(0,1fr) auto auto auto" }}
            >
              {name}
              <span className="af-row-end">
                {word ? <StatusChip tone={a.lifecycle_status === "rejected" ? "error" : "warning"} icon={WORD_ICON[a.lifecycle_status] ?? CircleHelp} label={word} quiet /> : comps}
              </span>
              <span className="af-row-end w-24" title={new Date(a.registered_at).toLocaleString()}>
                {formatRelativeTime(a.registered_at)}
              </span>
              <span className="flex w-16 justify-end opacity-0 transition-opacity duration-fill ease-lang group-hover/agent:opacity-100 group-focus-within/agent:opacity-100 [@media(hover:none)]:opacity-100">
                {status === "active" ? (
                  <button
                    type="button"
                    className="af-btn"
                    data-size="sm"
                    aria-label={`Revoke tags for ${a.agent_id}`}
                    onClick={() => (canAdmin ? setRevoke(a) : onNeedToken(`Revoking ${a.agent_id} needs the admin token.`))}
                  >
                    Revoke…
                  </button>
                ) : null}
              </span>
            </li>
          );
        })}
      </ul>
    );

  return (
    <section aria-label={title} className="flex min-w-0 flex-col gap-2">
      <div className="flex min-h-8 items-center justify-between gap-3 px-2">
        <h2 className="af-section-title flex items-baseline gap-2">
          {title}
          {agents.length ? (
            <span className="af-figure text-meta font-normal text-muted-foreground">
              {query.trim() ? `${rows.length} of ${agents.length}` : agents.length}
            </span>
          ) : null}
        </h2>
        {agents.length > 1 ? (
          <button
            type="button"
            className="af-btn"
            data-size="sm"
            aria-label={`Sorted by ${sort === "name" ? "name" : "newest"}. Sort by ${sort === "name" ? "newest" : "name"}`}
            onClick={() => setSort(sort === "name" ? "newest" : "name")}
          >
            {sort === "name" ? "By name" : "Newest first"}
          </button>
        ) : null}
      </div>
      {body}
      <RevokeDialog agent={revoke} onRevoke={doRevoke} onOpenChange={(o) => !o && setRevoke(null)} />
    </section>
  );
}
