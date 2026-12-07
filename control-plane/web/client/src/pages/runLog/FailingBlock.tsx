import * as React from "react";
import { useState } from "react";
import { CircleCheck, ChevronRight } from "lucide-react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Sparkline } from "@/components/kit/Sparkline";
import { StatusChip } from "@/components/kit/StatusChip";
import { Hint, Skel } from "@/components/kit/Kit";
import { StatusIcon } from "@/components/ui/status-pill";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import type { FailureGroup, RunLogFailures } from "@/services/runLogApi";

const nf = new Intl.NumberFormat();
const SHOWN = 5;
const DAY = 86_400_000;

/** "14:42–15:13" within a day, otherwise "Nov 9 – Nov 19". */
export function formatSeen(first: string, last: string): string {
  const a = new Date(first), b = new Date(last);
  const time = (d: Date) => d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
  const day = (d: Date) => d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  if (a.toDateString() === b.toDateString()) return a.getTime() === b.getTime() ? `${day(a)} ${time(a)}` : `${day(a)} ${time(a)}–${time(b)}`;
  return `${day(a)} – ${day(b)}`;
}

function GroupRow({ g, selected, isNew, onSelect }: { g: FailureGroup; selected: boolean; isNew: boolean; onSelect: () => void }) {
  const status = g.timed_out > g.failed ? "timeout" : "failed";
  const reasoners = g.reasoners.map((r) => `${r.value} ${nf.format(r.count)}`).join(" · ");
  return (
    <li>
      <button
        type="button"
        aria-pressed={selected}
        onClick={onSelect}
        title={g.example}
        className={cn(
          "group/cause grid h-8 w-full grid-cols-[1rem_minmax(0,2.2fr)_4.5rem_3rem_4.5rem_minmax(0,1.2fr)_9rem_4.5rem] items-center gap-3 rounded-lg px-2 text-left text-body",
          "transition-[background-color] duration-fill ease-lang [@media(hover:hover)]:hover:bg-accent",
          selected && "bg-press [@media(hover:hover)]:hover:bg-press",
        )}
      >
        <StatusIcon status={status} />
        <span className={cn("flex min-w-0 items-center gap-2")}>
          <span className={cn("truncate font-mono text-meta", statusTone.error.fg)} translate="no">
            {g.cause}
          </span>
          {isNew ? <StatusChip tone="warning" label="New" quiet /> : null}
        </span>
        {g.spark ? <Sparkline data={g.spark} failed={g.spark} height={14} stretch label={`${nf.format(g.count)} failures across the range`} /> : <span />}
        <span className="text-right font-medium tabular-nums">{nf.format(g.count)}</span>
        <span className="flex items-center gap-0.5" title={g.agents.map((a) => `${a.value} ${a.count}`).join(", ")}>
          {g.agents.slice(0, 3).map((a) => (
            <NodeAvatar key={a.value} id={a.value} size="xs" />
          ))}
          {g.agents.length > 3 ? <span className="text-meta text-muted-foreground">+{g.agents.length - 3}</span> : null}
        </span>
        <span className="truncate text-meta text-muted-foreground" title={reasoners} translate="no">
          {reasoners}
        </span>
        <span className="truncate text-meta tabular-nums text-muted-foreground">{formatSeen(g.first_seen, g.last_seen)}</span>
        <span className={cn("flex items-center justify-end gap-0.5 text-meta", selected ? "text-foreground" : "text-muted-foreground")}>
          {selected ? "Showing" : "Runs"}
          <ChevronRight className="size-3.5" aria-hidden />
        </span>
      </button>
    </li>
  );
}

/** The fold control: a chevron, the title and its counts. Shared by both secondary sections. */
export function FoldButton({
  open,
  controls,
  titleId,
  title,
  onToggle,
  children,
}: {
  open: boolean;
  controls: string;
  titleId: string;
  title: string;
  onToggle: () => void;
  children?: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-expanded={open}
      aria-controls={controls}
      onClick={onToggle}
      className={cn(
        "flex h-7 min-w-0 items-center gap-1.5 rounded-md px-1.5",
        "transition-[background-color] duration-fill ease-lang [@media(hover:hover)]:hover:bg-accent",
        open && "bg-press [@media(hover:hover)]:hover:bg-press",
      )}
    >
      <ChevronRight
        className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform duration-fill ease-lang", open && "rotate-90")}
        aria-hidden
      />
      <h2 id={titleId} className="af-section-title">
        {title}
      </h2>
      {children}
    </button>
  );
}

interface FailingSummaryProps {
  data?: RunLogFailures;
  loading: boolean;
  error?: string;
  open: boolean;
  onToggle: () => void;
  /** Jump to the newest failure outside the range. */
  onShowLast: () => void;
}

/**
 * One line for the window's failures: a fold button with the count and causes, or, with none, a quiet
 * "No failures in range" with the last one. The causes themselves are FailingList, shown on demand.
 */
export function FailingSummary({ data, loading, error, open, onToggle, onShowLast }: FailingSummaryProps) {
  const groups = data?.groups ?? [];
  if (loading && !data) return <Skel className="h-6 w-40" />;
  if (error && !data) {
    return (
      <p className="flex h-7 items-center gap-2 px-1.5 text-meta text-muted-foreground" role="status">
        Couldn't group failures.
      </p>
    );
  }
  if (!groups.length) {
    const last = data?.last_failure;
    return (
      <p aria-label="Failing" className="flex h-7 min-w-0 items-center gap-2 px-1.5 text-body">
        <CircleCheck className={cn("size-4 shrink-0", statusTone.success.fg)} aria-hidden />
        <span className="shrink-0 font-medium">No failures in range</span>
        {last ? (
          <>
            <span className="shrink-0 text-muted-foreground">· Last</span>
            <span className="shrink-0 tabular-nums text-muted-foreground">{formatSeen(last.at, last.at)}</span>
            <span className="shrink-0 text-muted-foreground" translate="no">
              {last.reasoner}
            </span>
            <span className={cn("min-w-0 truncate font-mono text-meta", statusTone.error.fg)} title={last.cause} translate="no">
              {last.cause}
            </span>
            <button
              type="button"
              onClick={onShowLast}
              className="flex h-7 shrink-0 items-center gap-0.5 rounded-md px-2 text-meta text-muted-foreground [@media(hover:hover)]:hover:bg-accent [@media(hover:hover)]:hover:text-foreground"
            >
              Show
              <ChevronRight className="size-3.5" aria-hidden />
            </button>
          </>
        ) : null}
      </p>
    );
  }
  return (
    <span className="flex min-w-0 items-center gap-1">
      <FoldButton open={open} controls="failing-list" titleId="failing-title" title="Failing" onToggle={onToggle}>
        <span className={cn("text-meta tabular-nums", statusTone.error.fg)}>
          {data?.exact ? "" : "≥ "}
          {nf.format(data?.total ?? 0)}
        </span>
        <span className="whitespace-nowrap text-meta tabular-nums text-muted-foreground">
          · {nf.format(groups.length)} {groups.length === 1 ? "cause" : "causes"}
        </span>
      </FoldButton>
      <Hint label="About causes">
        Failed and timed-out runs, grouped by error text with ids and numbers masked. HTTP status codes are kept. Pick a
        cause to list its runs.
      </Hint>
    </span>
  );
}

interface FailingListProps {
  data?: RunLogFailures;
  selected?: string;
  from: Date;
  to: Date;
  onSelect: (id: string | undefined) => void;
}

/** Failed and timed-out runs of the window, grouped by cause, most first. Picking one filters the runs. */
export function FailingList({ data, selected, from, to, onSelect }: FailingListProps) {
  const [all, setAll] = useState(false);
  const groups = data?.groups ?? [];
  const spanMs = to.getTime() - from.getTime();
  if (!groups.length) return null;

  const shown = all ? groups : groups.slice(0, SHOWN);
  const rest = groups.length - shown.length;
  const restRuns = groups.slice(SHOWN).reduce((a, g) => a + g.count, 0);
  return (
    <section id="failing-list" aria-labelledby="failing-title" className="flex flex-col gap-0.5">
      <ul className="flex flex-col">
        {shown.map((g) => (
          <GroupRow
            key={g.id}
            g={g}
            selected={selected === g.id}
            // New: first seen inside this window, for windows up to the 7-day look-back.
            isNew={spanMs < 7 * DAY && Date.parse(g.first_seen) >= from.getTime()}
            onSelect={() => onSelect(selected === g.id ? undefined : g.id)}
          />
        ))}
      </ul>
      {rest > 0 || all ? (
        <button
          type="button"
          className="h-7 self-start rounded-md px-2 text-meta text-muted-foreground [@media(hover:hover)]:hover:text-foreground"
          onClick={() => setAll((a) => !a)}
        >
          {all ? "Fewer" : `${nf.format(rest)} more · ${nf.format(restRuns)} ${restRuns === 1 ? "run" : "runs"}`}
        </button>
      ) : null}
    </section>
  );
}
