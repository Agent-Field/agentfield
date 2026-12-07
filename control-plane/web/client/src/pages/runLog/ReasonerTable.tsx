import { useState } from "react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Sparkline } from "@/components/kit/Sparkline";
import { Hint } from "@/components/kit/Kit";
import { cn } from "@/lib/utils";
import { statusTone } from "@/lib/theme";
import { formatDuration } from "@/utils/duration";
import { formatRelativeStarted } from "@/pages/runsPageUtils";
import { FoldButton } from "./FailingBlock";
import type { ReasonerSummary, RunLogReasoners } from "@/services/runLogApi";

const nf = new Intl.NumberFormat();
const SHOWN = 4;
const NODE_MARKS = 4;
const COLS =
    "grid-cols-[minmax(12rem,1.4fr)_5rem_4.5rem_6.5rem_4rem_4rem_3rem_6.5rem_5.5rem]";

function pct(n: number, of: number): string {
    const p = (n / of) * 100;
    return p >= 10
        ? `${Math.round(p)}%`
        : p >= 0.1
          ? `${p.toFixed(1)}%`
          : "<0.1%";
}

function Row({
    r,
    now,
    onSelect,
}: {
    r: ReasonerSummary;
    now: number;
    onSelect: () => void;
}) {
    const bad = r.failed + r.timed_out;
    const nodes = r.nodes.length ? r.nodes : [r.agent];
    const nodeRange =
        r.nodes_min && r.nodes_max && r.nodes_min !== r.nodes_max
            ? `${r.nodes_min}–${r.nodes_max}`
            : String(nodes.length);
    return (
        <li>
            <button
                type="button"
                onClick={onSelect}
                className={cn(
                    "grid h-8 w-full items-center gap-3 rounded-lg px-2 text-left text-body",
                    COLS,
                    "transition-[background-color] duration-fill ease-lang [@media(hover:hover)]:hover:bg-accent",
                )}
            >
                <span
                    className="flex min-w-0 items-baseline gap-2"
                    translate="no"
                >
                    <span className="truncate font-medium">{r.reasoner}</span>
                    <span className="truncate text-meta text-muted-foreground">
                        {r.agent}
                    </span>
                </span>
                <Sparkline
                    data={r.spark}
                    failed={r.spark_failed}
                    height={14}
                    stretch
                    label={`${nf.format(r.runs)} runs across the range`}
                />
                <span className="text-right tabular-nums">
                    {nf.format(r.runs)}
                </span>
                <span className="flex items-baseline justify-end gap-1.5 tabular-nums">
                    {bad ? (
                        <>
                            <span className={statusTone.error.fg}>
                                {nf.format(bad)}
                            </span>
                            <span className="text-meta text-muted-foreground">
                                {pct(bad, r.runs)}
                            </span>
                        </>
                    ) : null}
                </span>
                <span className="text-right tabular-nums text-muted-foreground">
                    {r.p50_ms != null ? formatDuration(r.p50_ms) : ""}
                </span>
                <span className="text-right tabular-nums">
                    {r.p95_ms != null ? formatDuration(r.p95_ms) : ""}
                </span>
                <span className="text-right tabular-nums text-muted-foreground">
                    {r.steps_p50 || ""}
                </span>
                <span
                    className="flex items-center gap-0.5"
                    title={nodes.join(", ")}
                >
                    {nodes.slice(0, NODE_MARKS).map((n) => (
                        <NodeAvatar key={n} id={n} size="xs" />
                    ))}
                    <span className="ml-1 text-meta tabular-nums text-muted-foreground">
                        {nodeRange}
                    </span>
                </span>
                <span className="truncate text-right text-meta tabular-nums text-muted-foreground">
                    {r.last_run_at
                        ? formatRelativeStarted(
                              Date.parse(r.last_run_at),
                              now,
                              false,
                          )
                        : ""}
                </span>
            </button>
        </li>
    );
}

/** The Reasoners fold button for the secondary strip. Nothing when the window has no reasoners. */
export function ReasonersFold({
    data,
    open,
    onToggle,
}: {
    data?: RunLogReasoners;
    open: boolean;
    onToggle: () => void;
}) {
    const count = data?.reasoners.length ?? 0;
    if (!count) return null;
    return (
        <span className="flex min-w-0 items-center gap-1">
            <FoldButton
                open={open}
                controls="reasoners-list"
                titleId="reasoners-title"
                title="Reasoners"
                onToggle={onToggle}
            >
                <span className="text-meta tabular-nums text-muted-foreground">
                    {nf.format(count)}
                </span>
            </FoldButton>
            <Hint label="About reasoners">
                Each entry reasoner in range, most failures first.{" "}
                {data?.duration_source === "rollup"
                    ? "p50 and p95 cover every finished run, to within about 12%."
                    : "p50 and p95 come from its latest 200 runs."}{" "}
                Steps and nodes come from its latest 5.
            </Hint>
        </span>
    );
}

/** Entry reasoners of the window, most failures first: a few rows, the rest one press away. */
export function ReasonerTable({
    data,
    now,
    onSelect,
}: {
    data?: RunLogReasoners;
    now: number;
    onSelect: (r: ReasonerSummary) => void;
}) {
    const [all, setAll] = useState(false);
    const list = data?.reasoners ?? [];
    if (!list.length) return null;
    const shown = all ? list : list.slice(0, SHOWN);
    const rest = list.length - shown.length;
    const head = (label: string, right = true) => (
        <span
            className={cn(
                "truncate text-meta font-medium text-muted-foreground",
                right && "text-right",
            )}
        >
            {label}
        </span>
    );
    return (
        <section
            id="reasoners-list"
            aria-labelledby="reasoners-title"
            className="flex flex-col gap-0.5"
        >
            <div className={cn("grid h-7 items-center gap-3 px-2", COLS)}>
                {head("Reasoner", false)}
                <span />
                {head("Runs")}
                {head("Failed")}
                {head("p50")}
                {head("p95")}
                {head("Steps")}
                {head("Nodes", false)}
                {head("Last run")}
            </div>
            <ul className="flex flex-col">
                {shown.map((r) => (
                    <Row
                        key={`${r.agent}/${r.reasoner}`}
                        r={r}
                        now={now}
                        onSelect={() => onSelect(r)}
                    />
                ))}
            </ul>
            {rest > 0 || all ? (
                <button
                    type="button"
                    className="h-7 self-start rounded-md px-2 text-meta text-muted-foreground [@media(hover:hover)]:hover:text-foreground"
                    onClick={() => setAll((a) => !a)}
                >
                    {all ? "Fewer" : `${nf.format(rest)} more`}
                </button>
            ) : null}
        </section>
    );
}
