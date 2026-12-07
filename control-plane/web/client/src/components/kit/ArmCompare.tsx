import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router";
import { ArrowRight, ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";
import { formatDuration } from "@/utils/duration";
import type { ArmStats, ChangeEntry } from "@/services/trafficApi";
import { bucketLabel, utcMoment } from "./timeLabels";

/*
 * One comparison vocabulary for a version split (node page) and a route (route page). An arm is one destination:
 * a version of a node, or a route arm. Arms keep one colour each, in order, from the categorical lines.
 *   SplitBar     the share each arm gets now.
 *   ArmChip      the arm's letter in its colour, plus its name.
 *   CompareTable runs, error %, p50, p95, runs/min per arm; deltas against the first arm; a sample hint.
 *   ArmCharts    throughput, error % and p95 per arm, overlaid on one time axis.
 *   HistoryList  who changed the split, when, from what to what, and why.
 */

const ARM_STROKE = ["stroke-line-1", "stroke-line-3", "stroke-line-5"];
const ARM_FILL = ["bg-line-1", "bg-line-3", "bg-line-5"];
const ARM_SVG_FILL = ["fill-line-1", "fill-line-3", "fill-line-5"];

/** Below this many finished runs an arm's figures are a hint, not a reading. */
export const LOW_SAMPLE = 30;

export interface ArmMeta {
  /** The key the stats carry: a version, or an arm id. */
  key: string;
  /** A, B, C. */
  letter: string;
  /** What the arm is: "v2.0.0", or "billing.process_invoice_v2". */
  name: string;
  share: number;
  /** Runs page link for this arm's runs. */
  runsTo?: string;
  state?: ReactNode;
}

export function armLetter(i: number): string {
  return String.fromCharCode(65 + i);
}

export function ArmChip({ index, name, className }: { index: number; name?: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-flex min-w-0 items-center gap-1.5", className)}>
      <span
        aria-hidden
        className={cn("inline-flex size-4 flex-none items-center justify-center rounded text-nano font-semibold text-white", ARM_FILL[index % 3])}
      >
        {armLetter(index)}
      </span>
      {name ? <span className="truncate font-mono text-meta text-foreground">{name}</span> : null}
    </span>
  );
}

/** The share each arm gets now. `preview` draws a planned split beside the live one. */
export function SplitBar({ shares, labels, className }: { shares: number[]; labels?: string[]; className?: string }) {
  const total = shares.reduce((a, b) => a + b, 0);
  return (
    <div className={cn("flex h-7 w-full overflow-hidden rounded-md bg-field", className)} role="img" aria-label={shares.map((s, i) => `${labels?.[i] ?? armLetter(i)} ${Math.round(s)}%`).join(", ")}>
      {total === 0 ? (
        <span className="flex flex-1 items-center justify-center text-meta text-muted-foreground">no traffic</span>
      ) : (
        shares.map((s, i) =>
          s > 0 ? (
            <span
              key={i}
              className={cn("af-figure flex min-w-0 items-center gap-1 overflow-hidden whitespace-nowrap px-2 text-meta font-medium text-white transition-[flex-grow] duration-fill ease-lang", ARM_FILL[i % 3])}
              style={{ flexGrow: s, flexBasis: 0 }}
            >
              {s >= 6 ? `${armLetter(i)} ${Math.round(s)}%` : null}
            </span>
          ) : null,
        )
      )}
    </div>
  );
}

function delta(v: number | null, base: number | null, fmt: (d: number) => string, lowerIsBetter = true): ReactNode {
  if (v === null || base === null) return null;
  const d = v - base;
  if (Math.abs(d) < 1e-9) return <span className="text-muted-foreground">±0</span>;
  const worse = lowerIsBetter ? d > 0 : d < 0;
  return <span className={worse ? "text-status-error" : "text-status-success"}>{(d > 0 ? "+" : "−") + fmt(Math.abs(d))}</span>;
}

function Cell({ value, sub, className }: { value: ReactNode; sub?: ReactNode; className?: string }) {
  return (
    <td className={cn("af-figure px-2 py-1.5 text-right align-top", className)}>
      <span className="block text-body text-foreground">{value}</span>
      {sub ? <span className="block text-nano">{sub}</span> : null}
    </td>
  );
}

/** Golden signals per arm in one table; the first arm is the baseline. */
export function CompareTable({ arms, stats, windowLabel }: { arms: ArmMeta[]; stats: ArmStats[]; windowLabel: string }) {
  const by = new Map(stats.map((s) => [s.key, s]));
  const base = by.get(arms[0]?.key ?? "");
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] border-collapse">
        <thead>
          <tr className="text-left text-meta text-muted-foreground">
            <th className="px-2 py-1 font-normal">Arm · {windowLabel}</th>
            <th className="px-2 py-1 text-right font-normal">Share</th>
            <th className="px-2 py-1 text-right font-normal">Runs</th>
            <th className="px-2 py-1 text-right font-normal">Errors</th>
            <th className="px-2 py-1 text-right font-normal">p50</th>
            <th className="px-2 py-1 text-right font-normal">p95</th>
            <th className="px-2 py-1 text-right font-normal">runs/min</th>
            <th className="w-8" />
          </tr>
        </thead>
        <tbody>
          {arms.map((a, i) => {
            const s = by.get(a.key);
            const finished = s?.runs ?? 0;
            const low = finished < LOW_SAMPLE;
            const isBase = i === 0;
            return (
              <tr key={a.key} className="border-t border-rule">
                <td className="px-2 py-1.5">
                  <span className="flex min-w-0 flex-wrap items-center gap-2">
                    <ArmChip index={i} name={a.name} />
                    {a.state}
                    {finished === 0 ? (
                      <span className="af-status-chip" data-tone="neutral">no runs yet</span>
                    ) : low ? (
                      <span className="af-status-chip" data-tone="warning" title={`Fewer than ${LOW_SAMPLE} finished runs: read as a hint`}>
                        low sample
                      </span>
                    ) : null}
                  </span>
                </td>
                <Cell value={`${Math.round(a.share)}%`} />
                <Cell value={finished.toLocaleString()} sub={s?.running ? <span className="text-muted-foreground">{s.running} running</span> : undefined} />
                <Cell
                  value={finished ? `${s!.error_pct.toFixed(1)}%` : "—"}
                  sub={!isBase && finished ? delta(s!.error_pct, base?.runs ? base.error_pct : null, (d) => `${d.toFixed(1)} pt`) : undefined}
                />
                <Cell value={formatDuration(s?.p50_ms ?? null)} sub={!isBase ? delta(s?.p50_ms ?? null, base?.p50_ms ?? null, (d) => formatDuration(d)) : undefined} />
                <Cell value={formatDuration(s?.p95_ms ?? null)} sub={!isBase ? delta(s?.p95_ms ?? null, base?.p95_ms ?? null, (d) => formatDuration(d)) : undefined} />
                <Cell value={s ? s.per_minute.toFixed(s.per_minute >= 10 ? 0 : 1) : "—"} />
                <td className="px-1 py-1.5 text-right align-top">
                  {a.runsTo ? (
                    <Link to={a.runsTo} className="af-icon-btn" aria-label={`Runs on ${a.name}`} title="Runs on this arm">
                      <ChevronRight aria-hidden className="size-4" />
                    </Link>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const H = 96;
const PAD = 6;

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(Math.round(el.getBoundingClientRect().width));
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

function MiniPlot({
  lines,
  width,
  top,
  tick,
  hover,
  onHover,
  label,
}: {
  lines: { index: number; values: (number | null)[] }[];
  width: number;
  top: number;
  tick: string;
  hover: number | null;
  onHover: (i: number | null) => void;
  label: string;
}) {
  const n = lines[0]?.values.length ?? 0;
  const x = (i: number) => ((i + 0.5) / Math.max(1, n)) * width;
  const y = (v: number) => PAD + (1 - v / top) * (H - PAD * 2);
  const path = (vals: (number | null)[]) => {
    let d = "";
    let pen = false;
    vals.forEach((v, i) => {
      if (v === null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  return (
    <svg
      width={width}
      height={H}
      role="img"
      aria-label={label}
      className="block overflow-visible"
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const i = Math.floor(((e.clientX - r.left) / r.width) * n);
        onHover(i >= 0 && i < n ? i : null);
      }}
      onMouseLeave={() => onHover(null)}
    >
      <line x1={0} x2={width} y1={y(top)} y2={y(top)} className="stroke-rule" strokeWidth={1} />
      <line x1={0} x2={width} y1={y(0)} y2={y(0)} className="stroke-rule" strokeWidth={1} />
      <text x={0} y={y(top) - 3} className="fill-muted-foreground text-nano tabular-nums">
        {tick}
      </text>
      {lines.map((l) => (
        <g key={l.index}>
          <path d={path(l.values)} fill="none" className={ARM_STROKE[l.index % 3]} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
          {l.values.map((v, i) =>
            v !== null && (l.values[i - 1] ?? null) === null && (l.values[i + 1] ?? null) === null ? (
              <circle key={i} cx={x(i)} cy={y(v)} r={2.5} className={ARM_SVG_FILL[l.index % 3]} />
            ) : null,
          )}
        </g>
      ))}
      {hover !== null ? <line x1={x(hover)} x2={x(hover)} y1={0} y2={H} className="stroke-foreground/40" strokeWidth={1} /> : null}
      {hover !== null
        ? lines.map((l) => {
            const v = l.values[hover];
            return v === null || v === undefined ? null : <circle key={l.index} cx={x(hover)} cy={y(v)} r={3.5} className={cn(ARM_SVG_FILL[l.index % 3], "stroke-panel")} strokeWidth={1.5} />;
          })
        : null}
    </svg>
  );
}

function compact(v: number): string {
  if (v >= 1000) return `${(v / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  if (v >= 10) return `${Math.round(v)}`;
  if (v >= 1) return v.toFixed(1).replace(/\.0$/, "");
  return v.toFixed(2);
}

/** Throughput, error % and p95 per arm, overlaid on one time axis. */
export function ArmCharts({ arms, stats, bucketSeconds }: { arms: ArmMeta[]; stats: ArmStats[]; bucketSeconds: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, width] = useWidth<HTMLDivElement>();
  const by = new Map(stats.map((s) => [s.key, s]));
  const rows = arms.map((a, index) => ({ a, index, s: by.get(a.key) }));
  const n = stats[0]?.series.length ?? 0;
  const minutes = bucketSeconds / 60;
  const plotW = Math.max(0, Math.floor((width - 24) / 3) - 24);
  const tput = rows.map((r) => ({ index: r.index, values: r.s ? r.s.series.map((b) => b.runs / minutes) : Array(n).fill(null) }));
  const errs = rows.map((r) => ({ index: r.index, values: r.s ? r.s.series.map((b) => (b.runs ? (b.failed / b.runs) * 100 : null)) : Array(n).fill(null) }));
  const p95 = rows.map((r) => ({ index: r.index, values: r.s ? r.s.series.map((b) => b.p95_ms) : Array(n).fill(null) }));
  const maxOf = (ls: { values: (number | null)[] }[], floor: number) => niceMax(Math.max(floor, ...ls.flatMap((l) => l.values.map((v) => v ?? 0))));
  const tTop = maxOf(tput, 0.1);
  const eTop = maxOf(errs, 1);
  const pTop = maxOf(p95, 10);
  const start = stats[0]?.series[0]?.start;
  const end = stats[0]?.series[n - 1]?.start;
  const at = hover !== null && stats[0]?.series[hover] ? bucketLabel(stats[0].series[hover].start, bucketSeconds) : null;
  const read = (ls: { index: number; values: (number | null)[] }[], fmt: (v: number) => string) =>
    hover === null ? null : (
      <span className="flex items-center gap-2">
        {ls.map((l) => (
          <span key={l.index} className="inline-flex items-center gap-1">
            <ArmChip index={l.index} />
            <span className="af-figure text-meta text-foreground">{l.values[hover] === null || l.values[hover] === undefined ? "—" : fmt(l.values[hover]!)}</span>
          </span>
        ))}
      </span>
    );
  const card = (title: string, ls: typeof tput, top: number, tick: string, fmt: (v: number) => string, label: string) => (
    <section className="flex min-w-0 flex-col gap-1.5 rounded-panel bg-well px-3 pb-2 pt-2.5">
      <header className="flex min-h-5 items-center justify-between gap-2">
        <h3 className="m-0 text-meta font-medium text-muted-foreground">{title}</h3>
        {read(ls, fmt)}
      </header>
      {plotW > 0 ? <MiniPlot lines={ls} width={plotW} top={top} tick={tick} hover={hover} onHover={setHover} label={label} /> : <div style={{ height: H }} />}
    </section>
  );
  return (
    <div ref={ref} className="flex min-w-0 flex-col gap-2">
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {card("Throughput · runs/min", tput, tTop, compact(tTop), compact, "Runs per minute per arm")}
        {card("Error rate", errs, eTop, `${compact(eTop)}%`, (v) => `${v.toFixed(1)}%`, "Error rate per arm")}
        {card("Latency p95", p95, pTop, formatDuration(pTop), (v) => formatDuration(v), "p95 latency per arm")}
      </div>
      <div className="af-figure flex items-center justify-between gap-4 px-1 text-meta text-muted-foreground">
        <span>{start ? bucketLabel(start, bucketSeconds) : ""}</span>
        <span className="flex items-center gap-3">{at ?? arms.map((a, i) => <ArmChip key={a.key} index={i} name={a.name} />)}</span>
        <span>{end ? `${bucketLabel(end, bucketSeconds)} UTC` : ""}</span>
      </div>
    </div>
  );
}

/** Who changed the split, when, and why. `describe` turns one entry into from → to. */
export function HistoryList({ items, describe, empty = "No changes yet" }: { items: ChangeEntry[]; describe: (e: ChangeEntry) => { from?: ReactNode; to: ReactNode; label?: ReactNode }; empty?: string }) {
  if (!items.length) return <p className="m-0 px-2 text-meta text-muted-foreground">{empty}</p>;
  return (
    <ul className="m-0 flex list-none flex-col p-0">
      {items.map((e) => {
        const d = describe(e);
        const reason = typeof e.payload?.reason === "string" ? (e.payload.reason as string) : "";
        return (
          <li key={e.seq} className="flex min-h-row items-center gap-3 border-t border-rule px-2 py-1.5 first:border-t-0">
            <span className="af-figure w-36 flex-none text-meta text-muted-foreground" title={utcMoment(e.at)}>
              {new Date(e.at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}
            </span>
            {d.label ? <span className="flex-none">{d.label}</span> : null}
            <span className="af-figure flex min-w-0 items-center gap-1.5 text-body text-foreground">
              {d.from !== undefined ? (
                <>
                  <span className="text-muted-foreground">{d.from}</span>
                  <ArrowRight aria-hidden className="size-3.5 text-muted-foreground" />
                </>
              ) : null}
              {d.to}
            </span>
            <span className="min-w-0 flex-1 truncate text-meta text-muted-foreground" title={reason}>
              {reason ? `“${reason}”` : ""}
            </span>
            <span className="flex-none text-meta text-muted-foreground">{e.actor}</span>
          </li>
        );
      })}
    </ul>
  );
}
