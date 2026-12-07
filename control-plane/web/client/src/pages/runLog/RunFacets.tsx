import { useState } from "react";
import type { ReactNode } from "react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Check, ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { StatusIcon } from "@/components/ui/status-pill";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import { getStatusLabel, SUCCEEDED_WITH_BLOCKS } from "@/utils/status";
import { formatDuration } from "@/utils/duration";
import type { FailureGroup, ReasonerSummary } from "@/services/runLogApi";
import { type FacetKey, type RunLogQuery } from "./runLogQuery";
import type { FacetCounts } from "./QueryBar";

const nf = new Intl.NumberFormat();

export const FACET_TITLES: Record<FacetKey, string> = {
  status: "Status",
  agent: "Agent node",
  reasoner: "Reasoner",
};

const SHOWN = 8;

/** One value row in a facet menu: check, mark, label, extra figures, count. */
function ValueRow({
  on,
  mark,
  label,
  title,
  extra,
  count,
  onToggle,
  onOnly,
}: {
  on: boolean;
  mark?: ReactNode;
  label: ReactNode;
  title?: string;
  extra?: ReactNode;
  /** Null when the window's counts don't split it out (a derived status the rollup doesn't keep). */
  count: number | null;
  onToggle: () => void;
  onOnly?: () => void;
}) {
  return (
    <li className="group/facet relative">
      <button
        type="button"
        aria-pressed={on}
        onClick={onToggle}
        className={cn(
          "flex h-8 w-full items-center gap-2 rounded-lg px-2 text-left text-body transition-[background-color] duration-fill ease-lang",
          "[@media(hover:hover)]:hover:bg-accent",
          on && "bg-press",
        )}
      >
        <span
          aria-hidden
          className={cn(
            "flex size-3.5 shrink-0 items-center justify-center rounded border border-line-strong",
            on && "border-primary bg-primary text-primary-foreground",
          )}
        >
          {on ? <Check className="size-3" strokeWidth={3} /> : null}
        </span>
        {mark}
        <span className="min-w-0 flex-1 truncate" title={title}>
          {label}
        </span>
        {extra}
        <span className="w-12 shrink-0 text-right text-meta tabular-nums text-muted-foreground">{count === null ? "" : nf.format(count)}</span>
      </button>
      {!on && onOnly ? (
        <button
          type="button"
          onClick={onOnly}
          className="absolute right-14 top-1/2 hidden h-6 -translate-y-1/2 rounded-md bg-accent px-1.5 text-meta text-muted-foreground [@media(hover:hover)]:group-hover/facet:block group-focus-within/facet:block focus-visible:block [@media(hover:hover)]:hover:text-foreground"
        >
          Only
        </button>
      ) : null}
    </li>
  );
}

function Empty({ loading, failed }: { loading: boolean; failed: boolean }) {
  return <p className="px-2 py-1.5 text-meta text-muted-foreground">{failed ? "Couldn't count" : loading ? "Counting…" : "None in range"}</p>;
}

function More({ rest, all, onToggle }: { rest: number; all: boolean; onToggle: () => void }) {
  if (rest <= 0 && !all) return null;
  return (
    <li>
      <button type="button" className="h-8 px-2 text-meta text-muted-foreground [@media(hover:hover)]:hover:text-foreground" onClick={onToggle}>
        {all ? "Fewer" : `${nf.format(rest)} more`}
      </button>
    </li>
  );
}

function toggle(q: RunLogQuery, k: FacetKey, v: string): RunLogQuery {
  const has = q[k].includes(v);
  return { ...q, run: undefined, [k]: has ? q[k].filter((x) => x !== v) : [...q[k], v] };
}

/** A facet's values with counts; a selected value stays listed at 0. */
function ValueList({
  facet,
  values,
  query,
  loading,
  failed,
  onChange,
  stats,
}: {
  facet: FacetKey;
  values: { value: string; count: number | null }[];
  query: RunLogQuery;
  loading: boolean;
  failed: boolean;
  onChange: (q: RunLogQuery) => void;
  stats?: Map<string, ReasonerSummary>;
}) {
  const [all, setAll] = useState(false);
  const selected = query[facet];
  const merged = [...values];
  for (const s of selected) if (!merged.some((v) => v.value === s)) merged.push({ value: s, count: 0 });
  // Succeeded with blocks is derived, not stored, so the window's counts carry it only once it is selected; it is
  // always offered, right after Succeeded.
  if (facet === "status" && merged.length > 0 && !merged.some((v) => v.value === SUCCEEDED_WITH_BLOCKS)) {
    const at = merged.findIndex((v) => v.value === "succeeded");
    merged.splice(at < 0 ? merged.length : at + 1, 0, { value: SUCCEEDED_WITH_BLOCKS, count: null });
  }
  const shown = all ? merged : merged.slice(0, SHOWN);
  if (!merged.length) return <Empty loading={loading} failed={failed} />;
  return (
    <ul className="space-y-px" aria-label={FACET_TITLES[facet]}>
      {shown.map((v) => {
        const st = stats?.get(v.value);
        const bad = st ? st.failed + st.timed_out : 0;
        return (
          <ValueRow
            key={v.value}
            on={selected.includes(v.value)}
            mark={facet === "status" ? <StatusIcon status={v.value} /> : facet === "agent" ? <NodeAvatar id={v.value} size="xs" /> : null}
            label={facet === "status" ? getStatusLabel(v.value) : v.value}
            title={v.value === SUCCEEDED_WITH_BLOCKS ? "Succeeded runs with calls blocked by policy" : v.value}
            extra={
              st ? (
                <>
                  <span className={cn("w-10 shrink-0 text-right text-meta tabular-nums", bad ? statusTone.error.fg : "text-transparent")} title="Failed or timed out">
                    {bad ? nf.format(bad) : "0"}
                  </span>
                  <span className="w-14 shrink-0 text-right text-meta tabular-nums text-muted-foreground" title="p95">
                    {st.p95_ms != null ? formatDuration(st.p95_ms) : ""}
                  </span>
                </>
              ) : null
            }
            count={v.count}
            onToggle={() => onChange(toggle(query, facet, v.value))}
            onOnly={merged.length > 1 ? () => onChange({ ...query, run: undefined, [facet]: [v.value] }) : undefined}
          />
        );
      })}
      <More rest={merged.length - shown.length} all={all} onToggle={() => setAll((a) => !a)} />
    </ul>
  );
}

/** Duration presets: the slow tail at the scale these runs take (ms to minutes). */
const DURATION_PRESETS: { label: string; minMs: number }[] = [
  { label: "Over 1 s", minMs: 1_000 },
  { label: "Over 10 s", minMs: 10_000 },
  { label: "Over 1 min", minMs: 60_000 },
  { label: "Over 10 min", minMs: 600_000 },
];

function FacetMenu({ label, active, wide, children }: { label: string; active: number; wide?: boolean; children: ReactNode }) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className={cn("h-8 gap-1 px-2.5 text-body", active > 0 && "bg-press")}>
          {label}
          {active > 0 ? <span className="tabular-nums text-muted-foreground">{active}</span> : null}
          <ChevronDown className="size-3.5 text-muted-foreground" aria-hidden />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className={cn("p-1", wide ? "w-[26rem]" : "w-72")}>
        <div className="max-h-80 overflow-y-auto overscroll-contain">{children}</div>
      </PopoverContent>
    </Popover>
  );
}

interface FacetButtonsProps {
  query: RunLogQuery;
  facets: FacetCounts;
  loading: boolean;
  failed?: boolean;
  onChange: (q: RunLogQuery) => void;
  causes: FailureGroup[];
  reasoners?: Map<string, ReasonerSummary>;
}

/** The query bar's filters: one menu per facet, each value with its count in the window. */
export function FacetButtons({ query, facets, loading, failed = false, onChange, causes, reasoners }: FacetButtonsProps) {
  const [allCauses, setAllCauses] = useState(false);
  const shownCauses = allCauses ? causes : causes.slice(0, SHOWN);
  return (
    <div className="flex flex-wrap items-center gap-0.5" role="group" aria-label="Filters">
      <FacetMenu label="Status" active={query.status.length}>
        <ValueList facet="status" values={facets.status ?? []} query={query} loading={loading} failed={failed} onChange={onChange} />
      </FacetMenu>
      <FacetMenu label="Cause" active={query.cause ? 1 : 0} wide>
        {causes.length ? (
          <ul className="space-y-px" aria-label="Cause">
            {shownCauses.map((g) => (
              <ValueRow
                key={g.id}
                on={query.cause === g.id}
                mark={<StatusIcon status={g.timed_out > g.failed ? "timeout" : "failed"} />}
                label={<span className="font-mono text-meta">{g.cause}</span>}
                title={g.example}
                count={g.count}
                onToggle={() => onChange({ ...query, run: undefined, cause: query.cause === g.id ? undefined : g.id })}
              />
            ))}
            <More rest={causes.length - shownCauses.length} all={allCauses} onToggle={() => setAllCauses((a) => !a)} />
          </ul>
        ) : (
          <p className="px-2 py-1.5 text-meta text-muted-foreground">No failures in range</p>
        )}
      </FacetMenu>
      <FacetMenu label="Agent node" active={query.agent.length}>
        <ValueList facet="agent" values={facets.agent ?? []} query={query} loading={loading} failed={failed} onChange={onChange} />
      </FacetMenu>
      <FacetMenu label="Reasoner" active={query.reasoner.length} wide>
        <div className="flex h-7 items-center gap-2 px-2 text-meta text-muted-foreground" aria-hidden>
          <span className="flex-1 pl-5">Reasoner</span>
          <span className="w-10 text-right">Failed</span>
          <span className="w-14 text-right">p95</span>
          <span className="w-12 text-right">Runs</span>
        </div>
        <ValueList facet="reasoner" values={facets.reasoner ?? []} query={query} loading={loading} failed={failed} onChange={onChange} stats={reasoners} />
      </FacetMenu>
      <FacetMenu label="Duration" active={query.minMs !== undefined || query.maxMs !== undefined ? 1 : 0}>
        <ul className="space-y-px" aria-label="Duration">
          {DURATION_PRESETS.map((d) => {
            const on = query.minMs === d.minMs && query.maxMs === undefined;
            return (
              <li key={d.minMs}>
                <button
                  type="button"
                  aria-pressed={on}
                  onClick={() => onChange({ ...query, run: undefined, minMs: on ? undefined : d.minMs, maxMs: undefined })}
                  className={cn(
                    "flex h-8 w-full items-center gap-2 rounded-lg px-2 text-left text-body [@media(hover:hover)]:hover:bg-accent",
                    on && "bg-press",
                  )}
                >
                  <span aria-hidden className={cn("flex size-3.5 items-center justify-center rounded-full border border-line-strong", on && "border-primary bg-primary text-primary-foreground")}>
                    {on ? <Check className="size-3" strokeWidth={3} /> : null}
                  </span>
                  {d.label}
                </button>
              </li>
            );
          })}
        </ul>
      </FacetMenu>
    </div>
  );
}
