import { ArrowRight, Ban, Hourglass, Tag } from "lucide-react";
import { AnyAgentAvatar, NodeAvatar, NodeName } from "@/components/kit/NodeAvatar";
import { StatusChip } from "@/components/kit/StatusChip";
import { cn } from "@/lib/utils";
import { listText, type Party } from "./accessModel";

/*
 * The parts a rule is drawn from, so a rule reads at a glance instead of as a sentence: who (faces and names), allow
 * or refuse (a glyph), which functions (mono chips) and when (limit chips). The sentence (ruleText) stays for screen
 * readers, search and the hover.
 */

/** Names shown beside faces before "+N". */
const NAMES = 2;

/** A party as faces: any agent as a globe, agents as their faces and names, tags no one holds as tag chips. */
export function PartyFaces({ party, className }: { party: Party; className?: string }) {
  if (party.any) {
    return (
      <span className={cn("inline-flex shrink-0 items-center gap-1.5 text-foreground", className)}>
        <AnyAgentAvatar size="sm" />
        Any agent
      </span>
    );
  }
  const held = party.agents.map((id) => ({ id, waiting: false }));
  const asked = party.waiting.map((id) => ({ id, waiting: true }));
  const all = [...held, ...asked];
  if (!all.length) {
    const tags = party.unheld.length ? party.unheld : party.tags;
    return (
      <span className={cn("inline-flex min-w-0 items-center gap-1", className)} title={`Agents tagged ${listText(tags)}; none holds it yet`}>
        {tags.map((t) => (
          <span key={t} className="af-chip" data-size="sm" translate="no">
            <Tag aria-hidden />
            {t}
          </span>
        ))}
      </span>
    );
  }
  if (all.length === 1) {
    const a = all[0];
    return <NodeName id={a.id} size="sm" health={a.waiting ? "waiting" : undefined} className={cn("font-medium text-foreground", className)} />;
  }
  const names = all.slice(0, NAMES).map((a) => a.id);
  const more = all.length - names.length;
  return (
    <span className={cn("inline-flex min-w-0 items-center gap-1.5", className)} title={all.map((a) => a.id).join(", ")} translate="no">
      <span className="flex shrink-0 items-center -space-x-1">
        {all.slice(0, 4).map((a) => (
          <NodeAvatar key={a.id} id={a.id} size="sm" health={a.waiting ? "waiting" : undefined} className="rounded-[7px] ring-2 ring-background" />
        ))}
      </span>
      <span className="truncate font-medium text-foreground">
        {names.join(", ")}
        {more > 0 ? <span className="font-normal text-muted-foreground"> +{more}</span> : null}
      </span>
    </span>
  );
}

/** Allow as a quiet arrow, refuse as a red ban: the verb of the rule. */
export function VerdictGlyph({ allow }: { allow: boolean }) {
  return allow ? (
    <ArrowRight aria-label="may call" className="size-3.5 shrink-0 text-status-success" />
  ) : (
    <span className="inline-flex shrink-0 items-center gap-1 text-meta font-medium text-status-error">
      <Ban aria-hidden className="size-3.5" />
      Refused
    </span>
  );
}

/** Function names as mono chips; none means every function. */
export function FnChips({ fns: given, except, all = "Any function" }: { fns: string[] | null; except?: string[]; all?: string }) {
  const fns = given && given.length && !given.includes("*") ? given : null;
  return (
    <span className="inline-flex min-w-0 flex-wrap items-center gap-1">
      {fns ? (
        fns.map((f) => (
          <span key={f} className="af-chip" data-size="sm" data-mono translate="no">
            {f}
          </span>
        ))
      ) : (
        <span className="text-meta text-muted-foreground">{all}</span>
      )}
      {except?.length ? (
        <>
          <span className="text-meta text-muted-foreground">except</span>
          {except.includes("*") ? (
            <span className="text-meta text-muted-foreground">all</span>
          ) : (
            except.map((f) => (
              <span key={f} className="af-chip line-through decoration-status-error/60" data-size="sm" data-mono translate="no">
                {f}
              </span>
            ))
          )}
        </>
      ) : null}
    </span>
  );
}

/** Limits ("amount ≤ 50,000") as chips: the condition the rule holds under. */
export function LimitChips({ limits }: { limits: string[] }) {
  if (!limits.length) return null;
  return (
    <span className="inline-flex flex-wrap items-center gap-1">
      {limits.map((l) => (
        <span key={l} className="af-chip" data-size="sm" data-mono title={`Only when ${l}`}>
          {l}
        </span>
      ))}
    </span>
  );
}

/** "Needs approval": the party only exists once an agent waiting for a tag is approved. */
export function WaitsChip() {
  return <StatusChip tone="gold" icon={Hourglass} label="Needs approval" quiet />;
}
