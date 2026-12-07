import { useEffect, useRef, useState, type ReactNode } from "react";
import { cn } from "@/lib/utils";
import { formatDuration } from "@/utils/duration";
import type { DevDashboard } from "@/services/dashboardService";
import { bucketLabel, utcMoment } from "./timeLabels";

/*
 * The golden signals as small multiples on one time axis: throughput, error rate, latency (p50/p95/p99 on a log
 * axis) and average in-flight. One crosshair moves across all four; each chart's header shows the window figure,
 * or the hovered bucket's. Dashed markers on every chart: node registrations (deploys), where runs stopped, and
 * failure spikes. Never two y-scales on one plot.
 */

const H = 104;
const PAD_TOP = 6;
const PAD_BOTTOM = 4;

type Point = { start: string; runs: number; failed: number; p50_ms?: number; p95_ms?: number; p99_ms?: number; in_flight?: number };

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

export type Marker = { index: number; kind: "register" | "stop" | "spike"; label: string };

export function chartMarkers(d: DevDashboard): Marker[] {
  const from = Date.parse(d.from);
  const step = d.bucket_seconds * 1000;
  const out = new Map<string, Marker & { labels: string[] }>();
  for (const c of d.changes) {
    const index = Math.floor((Date.parse(c.at) - from) / step);
    if (index < 0 || index >= d.series.length) continue;
    const key = `${c.kind}-${index}`;
    const m = out.get(key) ?? { index, kind: c.kind, label: "", labels: [] };
    m.labels.push(c.kind === "stop" ? `Last run · ${utcMoment(c.at)}` : c.label);
    out.set(key, m);
  }
  return [...out.values()].map(({ labels, ...m }) => ({ ...m, label: labels.length > 3 ? `${labels.length} nodes registered` : labels.join("\n") }));
}

type Series = { key: string; values: (number | null)[]; className: string; dash?: string; width?: number; label?: string };

function Plot({
  n,
  width,
  series,
  bars,
  y,
  ticks,
  hover,
  onHover,
  markers,
  label,
  onPick,
}: {
  n: number;
  width: number;
  series: Series[];
  /** Bars instead of lines for the first series (counts). */
  bars?: boolean;
  y: (v: number) => number;
  ticks: { v: number; label: string }[];
  hover: number | null;
  onHover: (i: number | null) => void;
  markers: Marker[];
  label: string;
  onPick?: (i: number) => void;
}) {
  const x = (i: number) => ((i + 0.5) / n) * width;
  const bw = Math.max(1, width / n - 2);
  const path = (vals: (number | null)[]) => {
    let d = "";
    let pen = false;
    vals.forEach((v, i) => {
      if (v === null || Number.isNaN(v)) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const dots = (vals: (number | null)[]) =>
    vals.map((v, i) => (v !== null && (vals[i - 1] ?? null) === null && (vals[i + 1] ?? null) === null ? { i, v } : null)).filter(Boolean) as { i: number; v: number }[];
  return (
    <svg
      width={width}
      height={H}
      role="img"
      aria-label={label}
      className={cn("block overflow-visible", onPick && "cursor-crosshair")}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const i = Math.floor(((e.clientX - r.left) / r.width) * n);
        onHover(i >= 0 && i < n ? i : null);
      }}
      onMouseLeave={() => onHover(null)}
      onClick={
        onPick
          ? (e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const i = Math.floor(((e.clientX - r.left) / r.width) * n);
              if (i >= 0 && i < n) onPick(i);
            }
          : undefined
      }
    >
      {ticks.map((t) => (
        <g key={t.v}>
          <line x1={0} x2={width} y1={y(t.v)} y2={y(t.v)} className="stroke-rule" strokeWidth={1} />
          <text x={0} y={y(t.v) - 3} className="fill-muted-foreground text-nano tabular-nums">
            {t.label}
          </text>
        </g>
      ))}
      {bars
        ? series[0].values.map((v, i) =>
            v ? <rect key={i} x={x(i) - bw / 2} y={y(v)} width={bw} height={Math.max(1, y(0) - y(v))} rx={Math.min(2, bw / 2)} className={series[0].className} /> : null,
          )
        : series.map((s) => (
            <g key={s.key}>
              <path d={path(s.values)} fill="none" className={s.className} strokeWidth={s.width ?? 2} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" />
              {dots(s.values).map((p) => (
                <circle key={p.i} cx={x(p.i)} cy={y(p.v)} r={2.5} className={s.className.replace("stroke-", "fill-")} />
              ))}
            </g>
          ))}
      {markers.map((m) => (
        <line
          key={`${m.kind}-${m.index}`}
          x1={x(m.index)}
          x2={x(m.index)}
          y1={0}
          y2={H}
          strokeDasharray="3 3"
          strokeWidth={1}
          className={m.kind === "register" ? "stroke-status-info" : m.kind === "stop" ? "stroke-foreground" : "stroke-status-error"}
        >
          <title>{m.label}</title>
        </line>
      ))}
      {hover !== null ? <line x1={x(hover)} x2={x(hover)} y1={0} y2={H} className="stroke-foreground/40" strokeWidth={1} /> : null}
      {hover !== null
        ? series.map((s) => {
            const v = s.values[hover];
            return v === null || v === undefined || bars ? null : <circle key={s.key} cx={x(hover)} cy={y(v)} r={3.5} className={cn(s.className.replace("stroke-", "fill-"), "stroke-panel")} strokeWidth={1.5} />;
          })
        : null}
    </svg>
  );
}

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

function linear(max: number) {
  const top = niceMax(max);
  return { top, y: (v: number) => PAD_TOP + (1 - v / top) * (H - PAD_TOP - PAD_BOTTOM) };
}

function compact(v: number, unit = ""): string {
  if (v === 0) return `0${unit}`;
  if (v >= 1000) return `${(v / 1000).toFixed(v >= 10_000 ? 0 : 1).replace(/\.0$/, "")}k${unit}`;
  if (v >= 10) return `${Math.round(v)}${unit}`;
  if (v >= 1) return `${v.toFixed(1).replace(/\.0$/, "")}${unit}`;
  return `${v.toFixed(2)}${unit}`;
}

function Card({ title, value, sub, legend, children }: { title: string; value: ReactNode; sub?: ReactNode; legend?: ReactNode; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-1.5 rounded-panel bg-well px-3 pb-2 pt-2.5">
      <header className="flex min-w-0 items-baseline justify-between gap-3">
        <h3 className="m-0 text-meta font-medium text-muted-foreground">{title}</h3>
        {legend}
      </header>
      <p className="af-figure m-0 flex items-baseline gap-1.5 text-heading font-semibold text-foreground">
        {value}
        {sub ? <span className="text-meta font-normal text-muted-foreground">{sub}</span> : null}
      </p>
      {children}
    </section>
  );
}

function Legend({ items }: { items: { label: string; className: string; dash?: string }[] }) {
  return (
    <span className="flex items-center gap-2.5 text-meta text-muted-foreground" aria-hidden>
      {items.map((i) => (
        <span key={i.label} className="inline-flex items-center gap-1">
          <svg width="14" height="6">
            <line x1="0" x2="14" y1="3" y2="3" strokeWidth="2" strokeDasharray={i.dash} className={i.className} />
          </svg>
          {i.label}
        </span>
      ))}
    </span>
  );
}

const LAT_TICKS = [1, 10, 100, 1_000, 10_000, 60_000, 600_000, 3_600_000, 86_400_000];

/** Axis words for a latency tick: 1ms, 100ms, 1s, 10s, 1m, 10m, 1h, 1d. */
function tickDuration(ms: number): string {
  if (ms < 1_000) return `${ms}ms`;
  if (ms < 60_000) return `${ms / 1_000}s`;
  if (ms < 3_600_000) return `${ms / 60_000}m`;
  if (ms < 86_400_000) return `${ms / 3_600_000}h`;
  return `${ms / 86_400_000}d`;
}

/**
 * `onPick` makes a click on any chart pick that bucket (the node page narrows its logs to it); `picked` shades it.
 */
export function SignalCharts({ d, runningNow, onPick, picked }: { d: DevDashboard; runningNow: number; onPick?: (i: number) => void; picked?: number | null }) {
  const [hover, setHover] = useState<number | null>(null);
  const [ref, width] = useWidth<HTMLDivElement>();
  const s: Point[] = d.series;
  const n = s.length;
  const minutes = d.bucket_seconds / 60;
  const markers = chartMarkers(d);
  const at = hover ?? picked ?? null;
  const h = at !== null ? s[at] ?? null : null;
  const plotW = Math.max(0, Math.floor((width - 12) / 2) - 24);

  // Throughput: runs per minute per bucket.
  const rpm = s.map((p) => p.runs / minutes);
  const rpmScale = linear(Math.max(...rpm, 0));
  // Error rate: % of runs failed or timed out; a gap where nothing ran.
  const err = s.map((p) => (p.runs ? (p.failed / p.runs) * 100 : null));
  const errScale = linear(Math.max(1, ...err.map((v) => v ?? 0)));
  // Latency on a log axis: durations span milliseconds to hours.
  const lat = (k: "p50_ms" | "p95_ms" | "p99_ms") => s.map((p) => p[k] ?? null);
  const latVals = [...lat("p50_ms"), ...lat("p99_ms")].filter((v): v is number => v !== null && v > 0);
  const lo = Math.max(1, Math.min(...(latVals.length ? latVals : [100])));
  const hi = Math.max(...(latVals.length ? latVals : [1000]));
  const logLo = Math.floor(Math.log10(lo));
  const logHi = Math.max(logLo + 1, Math.ceil(Math.log10(hi)));
  const latY = (v: number) => PAD_TOP + (1 - (Math.log10(Math.max(v, 1)) - logLo) / (logHi - logLo)) * (H - PAD_TOP - PAD_BOTTOM);
  const latTicks = LAT_TICKS.filter((t) => Math.log10(t) >= logLo && Math.log10(t) <= logHi).map((t) => ({ v: t, label: tickDuration(t) }));
  // In flight: average concurrent runs per bucket.
  const fly = s.map((p) => p.in_flight ?? null);
  const flyScale = linear(Math.max(0.1, ...fly.map((v) => v ?? 0)));

  const totalRpm = d.totals.runs / ((Date.parse(d.to) - Date.parse(d.from)) / 60_000);
  const failed = d.totals.failed + d.totals.timed_out;
  const peakFly = Math.max(0, ...fly.map((v) => v ?? 0));
  const when = h ? bucketLabel(h.start, d.bucket_seconds) : null;
  const latLegend = [
    { label: "p50", className: "stroke-line-1 opacity-50" },
    { label: "p95", className: "stroke-line-1" },
    { label: "p99", className: "stroke-line-2", dash: "4 3" },
  ];
  const plot = (props: Omit<Parameters<typeof Plot>[0], "n" | "width" | "hover" | "onHover" | "markers">) =>
    plotW > 0 ? <Plot n={n} width={plotW} hover={at} onHover={setHover} onPick={onPick} markers={markers} {...props} /> : <div style={{ height: H }} />;

  return (
    <div ref={ref} className="flex min-w-0 flex-col gap-2">
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <Card title="Throughput" value={h ? compact(h.runs / minutes) : compact(totalRpm)} sub={h ? `runs/min · ${when}` : "runs/min avg"}>
          {plot({
            series: [{ key: "rpm", values: rpm, className: "fill-status-success-fill" }],
            bars: true,
            y: rpmScale.y,
            ticks: [{ v: rpmScale.top, label: compact(rpmScale.top) }],
            label: `Throughput, runs per minute, peak ${compact(Math.max(...rpm, 0))}`,
          })}
        </Card>
        <Card
          title="Error rate"
          value={h ? (h.runs ? `${((h.failed / h.runs) * 100).toFixed(2)}%` : "—") : d.totals.runs ? `${((failed / d.totals.runs) * 100).toFixed(2)}%` : "—"}
          sub={h ? `${h.failed.toLocaleString()} failed · ${when}` : `${failed.toLocaleString()} failed`}
        >
          {plot({
            series: [{ key: "err", values: err, className: "stroke-status-error" }],
            y: errScale.y,
            ticks: [{ v: errScale.top, label: `${compact(errScale.top)}%` }],
            label: `Error rate, peak ${compact(Math.max(0, ...err.map((v) => v ?? 0)))}%`,
          })}
        </Card>
        <Card
          title="Latency"
          value={h ? formatDuration(h.p95_ms ?? null) : formatDuration(d.totals.p95_ms ?? null)}
          sub={h ? `p95 · ${when}` : d.latency === "rollup" ? `p95 · p50 ${formatDuration(d.totals.p50_ms ?? null)} · p99 ${formatDuration(d.totals.p99_ms ?? null)}` : "building"}
          legend={<Legend items={latLegend} />}
        >
          {latVals.length ? (
            plot({
              series: [
                { key: "p50", values: lat("p50_ms"), className: "stroke-line-1 opacity-50", width: 1.5 },
                { key: "p95", values: lat("p95_ms"), className: "stroke-line-1" },
                { key: "p99", values: lat("p99_ms"), className: "stroke-line-2", dash: "4 3", width: 1.5 },
              ],
              y: latY,
              ticks: latTicks,
              label: "Latency p50, p95 and p99 on a log scale",
            })
          ) : (
            <p className="m-0 flex items-center text-meta text-muted-foreground" style={{ height: H }}>
              {d.latency === "rollup" ? "No finished runs" : "Latency rollup building"}
            </p>
          )}
        </Card>
        <Card title="In flight" value={h ? compact(h.in_flight ?? 0) : runningNow.toLocaleString()} sub={h ? `avg · ${when}` : `now · peak avg ${compact(peakFly)}`}>
          {plot({
            series: [{ key: "fly", values: fly, className: "stroke-status-info" }],
            y: flyScale.y,
            ticks: [{ v: flyScale.top, label: compact(flyScale.top) }],
            label: `Average runs in flight, peak ${compact(peakFly)}`,
          })}
        </Card>
      </div>
      <div className="af-figure flex items-center justify-between gap-4 px-1 text-meta text-muted-foreground">
        <span>{bucketLabel(s[0]?.start ?? d.from, d.bucket_seconds)}</span>
        <span className="flex items-center gap-3" aria-hidden>
          <MarkerKey className="stroke-status-info" label="deploy" />
          <MarkerKey className="stroke-foreground" label="last run" />
          <MarkerKey className="stroke-status-error" label="spike" />
        </span>
        <span>{bucketLabel(s[n - 1]?.start ?? d.to, d.bucket_seconds)} UTC</span>
      </div>
    </div>
  );
}

function MarkerKey({ className, label }: { className: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      <svg width="6" height="12">
        <line x1="3" x2="3" y1="0" y2="12" strokeDasharray="3 3" className={className} />
      </svg>
      {label}
    </span>
  );
}
