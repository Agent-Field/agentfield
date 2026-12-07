import { memo, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent, ReactNode } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import type { RunLogHistogram } from "@/services/runLogApi";
import { formatTimeRange } from "./runLogQuery";
import { usePreview, type TimeBus } from "./timeBus";
import {
  clampDomain,
  fractionOf,
  liveEdge,
  MIN_SPAN,
  panBy,
  previewTransform,
  snapToLive,
  span,
  timeTicks,
  zoomAt,
  type Domain,
} from "./timeNavigator";

/**
 * Status groups. Runs that ended well or are still going stack up from the
 * baseline; failures and timeouts hang below it in their own lane on their own
 * scale, because at 0.1% of runs they vanish inside a shared bar. Failed keeps
 * a hatch so it never depends on hue alone.
 */
export const STATUS_GROUPS = [
  { key: "succeeded", label: "Succeeded", fill: "hsl(var(--status-success-fill))", lane: "up", statuses: ["succeeded", "completed", "success"] },
  // Derived (utils/status SUCCEEDED_WITH_BLOCKS): bucketed apart only while the filter names it.
  { key: "blocks", label: "Succeeded with blocks", fill: "hsl(var(--status-warning-fill))", lane: "up", statuses: ["succeeded_with_blocks"] },
  { key: "cancelled", label: "Cancelled", fill: "hsl(var(--status-neutral-fill))", lane: "up", statuses: ["cancelled", "canceled"] },
  { key: "active", label: "Running", fill: "hsl(var(--status-info-fill))", lane: "up", statuses: ["running", "pending", "queued", "waiting", "paused"] },
  { key: "failed", label: "Failed", fill: "hsl(var(--status-error-fill))", lane: "down", statuses: ["failed", "error"] },
  { key: "timeout", label: "Timed out", fill: "hsl(var(--status-warning-fill))", lane: "down", statuses: ["timeout"] },
] as const;

/** One stacked series: the bucket keys it sums, its lane and fill. */
export interface SeriesGroup {
  key: string;
  label: string;
  fill: string;
  lane: "up" | "down";
  statuses: readonly string[];
}

/**
 * What the timeline counts. Runs by default; the Logs page passes levels.
 * `other` takes bucket keys no group names; `hatch` marks the group drawn
 * with a hatch so it never depends on hue alone.
 */
export interface TimelineSeries {
  groups: readonly SeriesGroup[];
  other: string;
  hatch: string;
  noun: [string, string];
  /** Words for the down lane in the summary ("failed or timed out"). */
  downWords: string;
}

export const RUN_SERIES: TimelineSeries = {
  groups: STATUS_GROUPS,
  other: "cancelled",
  hatch: "failed",
  noun: ["run", "runs"],
  downWords: "failed or timed out",
};

export interface Bar {
  t: number;
  up: number;
  down: number;
  total: number;
  groups: Record<string, number>;
}

export function toBars(h: RunLogHistogram | undefined, series: TimelineSeries = RUN_SERIES): Bar[] {
  if (!h) return [];
  return h.buckets.map((b) => {
    const groups: Record<string, number> = {};
    for (const g of series.groups) groups[g.key] = 0;
    for (const [status, n] of Object.entries(b.counts)) {
      const g = series.groups.find((x) => x.statuses.includes(status));
      groups[g ? g.key : series.other] += n;
    }
    let down = 0;
    for (const g of series.groups) if (g.lane === "down") down += groups[g.key];
    return { t: Date.parse(b.start), up: b.total - down, down, total: b.total, groups };
  });
}

/**
 * A group's count as the tooltip says it. Succeeded counts every succeeded run, the ones with blocked calls too, as
 * the Succeeded filter lists them; "Succeeded with blocks" is the subset. The bars stack the two apart so none is
 * drawn twice.
 */
export function groupCount(bar: Bar, key: string): number {
  return key === "succeeded" ? (bar.groups.succeeded ?? 0) + (bar.groups.blocks ?? 0) : (bar.groups[key] ?? 0);
}

export function domainOf(h: RunLogHistogram): Domain {
  return { from: Date.parse(h.from), to: Date.parse(h.to) };
}

const nf = new Intl.NumberFormat();
const compact = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });
const GAP = 1;

export type DragMode = "brush" | "pan";

interface RunTimelineProps {
  /** The committed window: what the list shows. */
  domain: Domain;
  data: RunLogHistogram | undefined;
  loading: boolean;
  error?: string;
  /** The same query over the period just before, drawn as a dashed line. */
  previous?: RunLogHistogram;
  /** One facet value's share of each bar, outlined while its facet row is hovered. */
  highlight?: { label: string; data: RunLogHistogram | undefined };
  bus: TimeBus;
  onCommit: (d: Domain) => void;
  /** Plain drag selects a range (brush) or moves the window (pan); Shift swaps them. */
  dragMode?: DragMode;
  /** Heights of the run lane and the failure lane. */
  upHeight?: number;
  downHeight?: number;
  toolbar?: ReactNode;
  showAxis?: boolean;
  className?: string;
  /** What the bars count; runs by status unless given. */
  series?: TimelineSeries;
}

interface Layout {
  W: number;
  up: number;
  down: number;
  upMax: number;
  downMax: number;
}

/** The bars, drawn once per answer and moved by transform while previewing. */
const BarsLayer = memo(function BarsLayer({
  bars,
  dd,
  step,
  layout,
  previous,
  highlight,
  hatchId,
  series,
}: {
  series: TimelineSeries;
  bars: Bar[];
  dd: Domain;
  step: number;
  layout: Layout;
  previous: Bar[] | null;
  highlight: Bar[] | null;
  hatchId: string;
}) {
  const { W, up: UPH, down: DOWNH, upMax, downMax } = layout;
  const H = UPH + DOWNH + 3;
  const UP = series.groups.filter((g) => g.lane === "up");
  const DOWN = series.groups.filter((g) => g.lane === "down");
  const xOf = (t: number) => fractionOf(dd, t) * W;
  const bw = Math.max(1, (step / span(dd)) * W - GAP);
  const hUp = (n: number) => (n / upMax) * UPH;
  const hDown = (n: number) => (n > 0 ? Math.max(2, (n / downMax) * DOWNH) : 0);
  const base = UPH + 1.5;

  const stepLine = (rows: Bar[], value: (b: Bar) => number, y: (v: number) => number) => {
    let d = "";
    rows.forEach((b, i) => {
      const x0 = xOf(b.t + span(dd));
      const x1 = x0 + bw + GAP;
      const yy = y(value(b));
      d += `${i === 0 ? "M" : "L"}${x0.toFixed(1)},${yy.toFixed(1)}H${x1.toFixed(1)}`;
    });
    return d;
  };

  return (
    <svg width={W} height={H} aria-hidden className="block">
      <defs>
        <pattern id={hatchId} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="4" stroke="hsl(var(--background))" strokeWidth="1.5" strokeOpacity="0.55" />
        </pattern>
      </defs>
      {bars.map((b) => {
        const x = xOf(b.t);
        const out: ReactNode[] = [];
        let y = UPH;
        for (const g of UP) {
          const n = b.groups[g.key];
          if (!n) continue;
          const gh = Math.max(1, hUp(n));
          y -= gh;
          out.push(<rect key={g.key} x={x} y={y} width={bw} height={gh} fill={g.fill} />);
        }
        let yd = base + 1.5;
        for (const g of DOWN) {
          const n = b.groups[g.key];
          if (!n) continue;
          const gh = hDown(n);
          out.push(<rect key={g.key} x={x} y={yd} width={bw} height={gh} fill={g.fill} />);
          if (g.key === series.hatch) out.push(<rect key="hatch" x={x} y={yd} width={bw} height={gh} fill={`url(#${hatchId})`} />);
          yd += gh;
        }
        return <g key={b.t}>{out}</g>;
      })}
      <line x1={-W} x2={2 * W} y1={base} y2={base} stroke="hsl(var(--border))" />
      {highlight
        ? highlight.map((b) => {
            const x = xOf(b.t);
            const hu = b.up ? Math.max(1, hUp(b.up)) : 0;
            const hd = hDown(b.down);
            return (
              <g key={b.t} fill="none" stroke="hsl(var(--foreground))" strokeWidth={1.25}>
                {hu ? <rect x={x + 0.6} y={UPH - hu + 0.6} width={Math.max(0, bw - 1.2)} height={Math.max(0, hu - 1.2)} /> : null}
                {hd ? <rect x={x + 0.6} y={base + 2.1} width={Math.max(0, bw - 1.2)} height={Math.max(0, hd - 1.2)} /> : null}
              </g>
            );
          })
        : null}
      {previous ? (
        <g fill="none" stroke="hsl(var(--foreground))" strokeOpacity={0.55} strokeWidth={1.25} strokeDasharray="3 2">
          <path d={stepLine(previous, (b) => b.up, (v) => UPH - (v ? hUp(v) : 0))} />
          <path d={stepLine(previous, (b) => b.down, (v) => base + 1.5 + hDown(v))} />
        </g>
      ) : null}
    </svg>
  );
});

function formatTick(t: number, step: number, day: boolean): string {
  const d = new Date(t);
  if (step >= 86_400_000 || day) return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  return d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}

/** Ticks follow the previewed window, so a drag reads true while it moves. */
function Axis({ bus, domain, width }: { bus: TimeBus; domain: Domain; width: number }) {
  const preview = usePreview(bus);
  const d = preview ?? domain;
  const { ticks, step } = timeTicks(d, width);
  return (
    <div className="relative h-4 overflow-hidden text-meta tabular-nums text-muted-foreground" aria-hidden>
      {ticks.map((k) => {
        const x = fractionOf(d, k.t) * width;
        if (x < 24 || x > width - 24) return null;
        return (
          <span key={k.t} className={cn("absolute top-0.5 -translate-x-1/2 whitespace-nowrap", k.day && "text-foreground")} style={{ left: x }}>
            {formatTick(k.t, step, k.day)}
          </span>
        );
      })}
    </div>
  );
}

export function RunTimeline({
  domain,
  data,
  loading,
  error,
  previous,
  highlight,
  bus,
  onCommit,
  dragMode = "brush",
  upHeight = 48,
  downHeight = 18,
  toolbar,
  showAxis = true,
  className,
  series = RUN_SERIES,
}: RunTimelineProps) {
  const plotRef = useRef<HTMLDivElement>(null);
  const layerRef = useRef<HTMLDivElement>(null);
  const brushRef = useRef<HTMLDivElement>(null);
  const markerRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  const [cursor, setCursor] = useState<{ anchor: number; head: number } | null>(null);
  const gesture = useRef<{ kind: DragMode; x0: number; start: Domain; moved: boolean } | null>(null);
  const wheelTimer = useRef<number | undefined>(undefined);
  const ids = useId().replace(/:/g, "");
  const hatchId = `${ids}-hatch`;

  useEffect(() => {
    const el = plotRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const bars = useMemo(() => toBars(data, series), [data, series]);
  const dd = useMemo(() => (data ? domainOf(data) : domain), [data, domain]);
  const step = (data?.bucket_seconds ?? 60) * 1000;
  const prevBars = useMemo(() => {
    if (!previous || !data) return null;
    // Only when the earlier period was counted with the same bars.
    if (previous.bucket_seconds !== data.bucket_seconds || span(domainOf(previous)) !== span(dd)) return null;
    return toBars(previous, series);
  }, [previous, data, dd, series]);
  const hiBars = useMemo(() => {
    const h = highlight?.data;
    if (!h || !data || h.bucket_seconds !== data.bucket_seconds || h.from !== data.from) return null;
    return toBars(h, series);
  }, [highlight, data, series]);

  const layout: Layout = useMemo(() => {
    const upMax = Math.max(1, ...bars.map((b) => b.up), ...(prevBars ?? []).map((b) => b.up));
    const downMax = Math.max(1, ...bars.map((b) => b.down), ...(prevBars ?? []).map((b) => b.down));
    // Only failures in view (a status filter): the failure lane takes the
    // plot's height, so a failures-only search reads as a chart, not a sliver.
    const all = [...bars, ...(prevBars ?? [])];
    const failuresOnly = all.every((b) => b.up === 0) && all.some((b) => b.down > 0);
    if (failuresOnly) return { W: width, up: 4, down: upHeight + downHeight - 4, upMax, downMax };
    return { W: width, up: upHeight, down: downHeight, upMax, downMax };
  }, [bars, prevBars, width, upHeight, downHeight]);
  const plotH = upHeight + downHeight + 3;

  /* ── Painting the preview: style only, never React state ─────────── */
  const latest = useRef({ dd, domain, width });
  latest.current = { dd, domain, width };
  // A committed jump (click, brush, keys, buttons) eases the old bars to the new window once;
  // a drag or wheel already showed it, and new counts replace the bars in place.
  const glide = useRef(false);
  const paint = useCallback(() => {
    const { dd: rendered, domain: committed, width: w } = latest.current;
    const target = bus.getPreview() ?? committed;
    const layer = layerRef.current;
    if (layer && w) {
      const same = rendered.from === target.from && rendered.to === target.to;
      layer.style.transition = glide.current ? "transform var(--dur-enter) var(--ease)" : "none";
      glide.current = false;
      layer.style.transform = same ? "" : previewTransform(rendered, target, w);
    }
    const m = markerRef.current;
    const t = bus.getMarker();
    if (m) {
      if (t === null || t < target.from || t > target.to || !w) m.style.opacity = "0";
      else {
        m.style.opacity = "1";
        m.style.transform = `translate3d(${(fractionOf(target, t) * w).toFixed(1)}px,0,0)`;
      }
    }
  }, [bus]);
  useEffect(() => bus.subscribe(paint), [bus, paint]);
  // A preview stays up until the window it committed arrives, so the bars never flash back.
  const lastDomain = useRef(domain);
  useEffect(() => {
    const moved = lastDomain.current.from !== domain.from || lastDomain.current.to !== domain.to;
    lastDomain.current = domain;
    if (!moved) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    glide.current = bus.getPreview() === null && !reduce;
    if (bus.getPreview()) bus.setPreview(null);
    else paint();
  }, [bus, paint, domain]);
  useEffect(paint, [paint, dd, width]);

  const target = () => bus.getPreview() ?? domain;
  const fracAt = (clientX: number) => {
    const r = plotRef.current!.getBoundingClientRect();
    return Math.min(1, Math.max(0, (clientX - r.left) / r.width));
  };
  const barAt = (frac: number): number | null => {
    const d = target();
    const t = d.from + frac * span(d);
    const i = bars.findIndex((b) => t >= b.t && t < b.t + step);
    return i < 0 ? null : i;
  };
  const barSpan = (i: number): Domain => ({ from: bars[i].t, to: bars[i].t + step });

  const paintBrush = (a: number | null, b?: number) => {
    const el = brushRef.current;
    if (!el) return;
    if (a === null || b === undefined) {
      el.style.opacity = "0";
      return;
    }
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    el.style.opacity = "1";
    el.style.transform = `translate3d(${(lo * width).toFixed(1)}px,0,0)`;
    el.style.width = `${Math.max(2, (hi - lo) * width).toFixed(1)}px`;
  };

  const commitDomain = (d: Domain) => {
    const edge = liveEdge(Date.now());
    const snapped = snapToLive(clampDomain(d, edge), edge, Math.max(60_000, span(d) * 0.02));
    onCommit(snapped);
  };

  const onPointerDown = (e: ReactPointerEvent) => {
    if (!bars.length || e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const kind: DragMode = e.shiftKey ? (dragMode === "brush" ? "pan" : "brush") : dragMode;
    gesture.current = { kind, x0: e.clientX, start: target(), moved: false };
    setHover(null);
  };
  const onPointerMove = (e: ReactPointerEvent) => {
    const g = gesture.current;
    if (!g) {
      const i = barAt(fracAt(e.clientX));
      if (i !== hover) setHover(i);
      return;
    }
    if (!g.moved && Math.abs(e.clientX - g.x0) < 3) return;
    g.moved = true;
    if (g.kind === "brush") {
      const r = plotRef.current!.getBoundingClientRect();
      paintBrush((g.x0 - r.left) / r.width, fracAt(e.clientX));
    } else {
      const dx = (e.clientX - g.x0) / width;
      bus.setPreview(panBy(g.start, -dx * span(g.start), liveEdge(Date.now())));
    }
  };
  const onPointerUp = (e: ReactPointerEvent) => {
    const g = gesture.current;
    gesture.current = null;
    if (!g) return;
    if (!g.moved) {
      // A click on a bar zooms into it.
      const i = barAt(fracAt(e.clientX));
      if (i !== null) {
        const s = barSpan(i);
        const pad = Math.max(0, MIN_SPAN - span(s)) / 2;
        commitDomain({ from: s.from - pad, to: s.to + pad });
      }
      return;
    }
    if (g.kind === "brush") {
      paintBrush(null);
      const r = plotRef.current!.getBoundingClientRect();
      const a = (g.x0 - r.left) / r.width;
      const b = fracAt(e.clientX);
      const d = g.start;
      commitDomain({ from: d.from + Math.min(a, b) * span(d), to: d.from + Math.max(a, b) * span(d) });
    } else {
      const p = bus.getPreview();
      if (p) commitDomain(p);
    }
  };

  // Wheel and trackpad pinch zoom around the pointer; a sideways swipe pans.
  // The listener is non-passive so the page doesn't scroll under the chart.
  const wheelRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelRef.current = (e: WheelEvent) => {
    if (!bars.length || !width) return;
    e.preventDefault();
    const edge = liveEdge(Date.now());
    const d = target();
    const next =
      Math.abs(e.deltaX) > Math.abs(e.deltaY)
        ? panBy(d, (e.deltaX / width) * span(d), edge)
        : zoomAt(d, Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0025)), fracAt(e.clientX), edge);
    bus.setPreview(next);
    setHover(null);
    window.clearTimeout(wheelTimer.current);
    wheelTimer.current = window.setTimeout(() => {
      const p = bus.getPreview();
      if (p) commitDomain(p);
    }, 220);
  };
  useEffect(() => {
    const el = plotRef.current;
    if (!el) return;
    const fn = (e: WheelEvent) => wheelRef.current(e);
    el.addEventListener("wheel", fn, { passive: false });
    return () => el.removeEventListener("wheel", fn);
  }, []);
  useEffect(() => () => window.clearTimeout(wheelTimer.current), []);

  /* ── Keyboard: a bar cursor that reads like hover ────────────────── */
  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (!bars.length) return;
    const n = bars.length;
    const edge = liveEdge(Date.now());
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      if (e.altKey) {
        // Alt moves the window a quarter of its width.
        commitDomain(panBy(domain, (e.key === "ArrowRight" ? 0.25 : -0.25) * span(domain), edge));
        return;
      }
      const stepBy = e.key === "ArrowRight" ? 1 : -1;
      setCursor((c) => {
        const base = c ?? { anchor: n - 1, head: n - 1 };
        const head = Math.min(n - 1, Math.max(0, base.head + stepBy));
        return { anchor: e.shiftKey ? base.anchor : head, head };
      });
      return;
    }
    if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const head = e.key === "Home" ? 0 : n - 1;
      setCursor((c) => ({ anchor: e.shiftKey && c ? c.anchor : head, head }));
      return;
    }
    if (e.key === "Enter" && cursor) {
      e.preventDefault();
      const lo = Math.min(cursor.anchor, cursor.head);
      const hi = Math.max(cursor.anchor, cursor.head);
      const s = { from: bars[lo].t, to: bars[hi].t + step };
      const pad = Math.max(0, MIN_SPAN - span(s)) / 2;
      commitDomain({ from: s.from - pad, to: s.to + pad });
      setCursor(null);
      return;
    }
    if (e.key === "+" || e.key === "=" || e.key === "-" || e.key === "_") {
      e.preventDefault();
      const anchor = cursor ? (bars[cursor.head].t + step / 2 - domain.from) / span(domain) : 0.5;
      commitDomain(zoomAt(domain, e.key === "-" || e.key === "_" ? 2 : 0.5, anchor, edge));
      return;
    }
    if (e.key === "Escape" && cursor) {
      e.stopPropagation();
      setCursor(null);
    }
  };
  useEffect(() => {
    if (!cursor || !width) return paintBrush(null);
    const d = domain;
    const lo = Math.min(cursor.anchor, cursor.head);
    const hi = Math.max(cursor.anchor, cursor.head);
    if (!bars[lo] || !bars[hi]) return;
    paintBrush(fractionOf(d, bars[lo].t), fractionOf(d, bars[hi].t + step));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cursor, width, domain, bars, step]);
  useEffect(() => setCursor(null), [data?.from, data?.to]);

  /* ── Words for the reader and the screen reader ──────────────────── */
  const shown = cursor ? cursor.head : hover;
  const bar = shown !== null && bars[shown] ? bars[shown] : null;
  const prevBar = bar && prevBars ? prevBars[shown!] : null;
  const hiBar = bar && hiBars ? hiBars.find((b) => b.t === bar.t) : null;
  const [one, many] = series.noun;
  const describe = (b: Bar) =>
    `${formatTimeRange(new Date(b.t), new Date(b.t + step))}: ${nf.format(b.total)} ${b.total === 1 ? one : many}` +
    series.groups
      .filter((g) => g.lane === "down" && b.groups[g.key])
      .map((g) => `, ${nf.format(b.groups[g.key])} ${g.label.toLowerCase()}`)
      .join("") +
    (prevBar ? `. Previous period: ${nf.format(prevBar.total)}` : "");
  const summary = useMemo(() => {
    if (!data) return "";
    if (!data.total) return `No ${many} in this range.`;
    const peak = bars.reduce((a, b) => (b.total > a.total ? b : a), bars[0]);
    const failed = bars.reduce((a, b) => a + b.down, 0);
    return `${nf.format(data.total)} ${many}, ${nf.format(failed)} ${series.downWords}. Busiest: ${formatTimeRange(new Date(peak.t), new Date(peak.t + step))} with ${nf.format(peak.total)}.`;
  }, [data, bars, step, many, series]);
  const present = series.groups.filter((g) => bars.some((b) => b.groups[g.key] > 0));
  const barX = bar ? fractionOf(domain, bar.t) * width : 0;
  const barW = bar ? Math.max(2, (step / span(domain)) * width) : 0;

  return (
    <div className={cn("relative select-none", className)}>
      <div className="flex h-6 items-center justify-between gap-3 text-meta tabular-nums text-muted-foreground">
        <ul className="flex min-w-0 items-center gap-3" aria-label="Legend">
          {(present.length ? present : series.groups.slice(0, 1)).map((g) => (
            <li key={g.key} className="flex items-center gap-1.5 whitespace-nowrap">
              <svg width="8" height="8" aria-hidden className="shrink-0">
                <rect width="8" height="8" rx="2" fill={g.fill} />
                {g.key === series.hatch ? <rect width="8" height="8" rx="2" fill={`url(#${hatchId})`} /> : null}
              </svg>
              {g.label}
            </li>
          ))}
          {prevBars ? (
            <li className="flex items-center gap-1.5 whitespace-nowrap">
              <svg width="12" height="8" aria-hidden className="shrink-0">
                <line x1="0" x2="12" y1="4" y2="4" stroke="hsl(var(--foreground))" strokeOpacity={0.55} strokeWidth={1.25} strokeDasharray="3 2" />
              </svg>
              Previous period
            </li>
          ) : null}
          {highlight ? (
            <li className="flex min-w-0 items-center gap-1.5 whitespace-nowrap text-foreground">
              <svg width="8" height="8" aria-hidden className="shrink-0">
                <rect x="0.6" y="0.6" width="6.8" height="6.8" rx="1.5" fill="none" stroke="hsl(var(--foreground))" strokeWidth={1.25} />
              </svg>
              <span className="truncate">{highlight.label}</span>
            </li>
          ) : null}
        </ul>
        {toolbar}
      </div>
      <div className="relative flex gap-2">
        <div
          className="flex w-9 shrink-0 flex-col justify-between text-right text-meta tabular-nums text-muted-foreground"
          style={{ height: plotH }}
          aria-hidden
        >
          <span className="-mt-1">{data && bars.some((b) => b.up) ? compact.format(layout.upMax) : ""}</span>
          <span className={cn("-mb-1", bars.some((b) => b.down) ? "text-status-error" : undefined)}>
            {data ? (bars.some((b) => b.down) ? compact.format(layout.downMax) : "0") : ""}
          </span>
        </div>
        <div className="relative min-w-0 flex-1">
          <div
            ref={plotRef}
            role="group"
            tabIndex={0}
            aria-roledescription="timeline"
            aria-label={`${many[0].toUpperCase()}${many.slice(1)} over time. Scroll to zoom, ${dragMode === "brush" ? "drag to select a range, Shift-drag to move" : "drag to move, Shift-drag to select a range"}, click a bar to zoom into it. Keys: arrows pick bars, Shift extends, Enter zooms in, plus and minus zoom, Alt with arrows moves the window.`}
            aria-describedby={`${ids}-summary`}
            className={cn(
              "relative touch-none overflow-hidden rounded-sm outline-none focus-visible:shadow-[0_0_0_1.5px_hsl(var(--ring))]",
              dragMode === "pan" ? "cursor-grab active:cursor-grabbing" : "cursor-crosshair",
            )}
            style={{ height: plotH }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={() => {
              gesture.current = null;
              paintBrush(null);
              bus.setPreview(null);
            }}
            onPointerLeave={() => setHover(null)}
            onKeyDown={onKeyDown}
            onBlur={() => setCursor(null)}
          >
            {error && !data ? (
              <p className="flex h-full items-center justify-center text-body text-muted-foreground">Couldn't count {many} over time. {error}</p>
            ) : loading && !data ? (
              <div className="flex h-full items-end gap-0.5" aria-hidden>
                {Array.from({ length: 64 }, (_, i) => (
                  <Skeleton key={i} className="flex-1 rounded-sm" style={{ height: `${20 + ((i * 37) % 60)}%` }} />
                ))}
              </div>
            ) : width ? (
              <div ref={layerRef} className="absolute inset-0 origin-left" style={{ willChange: "transform" }}>
                <BarsLayer series={series} bars={bars} dd={dd} step={step} layout={layout} previous={prevBars} highlight={hiBars} hatchId={hatchId} />
              </div>
            ) : null}
            {bar && !gesture.current ? (
              <div
                aria-hidden
                className="pointer-events-none absolute inset-y-0 left-0 rounded-sm bg-foreground/10"
                style={{ transform: `translate3d(${barX.toFixed(1)}px,0,0)`, width: barW }}
              />
            ) : null}
            <div
              ref={brushRef}
              aria-hidden
              className="pointer-events-none absolute inset-y-0 left-0 rounded-sm border border-foreground/40 bg-foreground/10 opacity-0"
            />
            <div ref={markerRef} aria-hidden className="pointer-events-none absolute inset-y-0 left-0 w-px bg-foreground opacity-0" />
          </div>
          {bar ? (
            <div
              role="presentation"
              className="pointer-events-none absolute bottom-full z-20 mb-1 min-w-48 -translate-x-1/2 rounded-lg bg-tip px-2.5 py-2 text-meta text-tip-foreground shadow-float"
              style={{ left: Math.min(Math.max(barX + barW / 2, 100), width - 100) }}
            >
              <p className="font-medium tabular-nums">{formatTimeRange(new Date(bar.t), new Date(bar.t + step))}</p>
              <p className="mt-0.5 tabular-nums text-tip-foreground/70">
                {nf.format(bar.total)} {bar.total === 1 ? one : many}
                {prevBar ? ` · previous ${nf.format(prevBar.total)}` : ""}
              </p>
              <ul className="mt-1.5 space-y-0.5">
                {series.groups.filter((g) => bar.groups[g.key] > 0).map((g) => (
                  <li key={g.key} className="flex items-center justify-between gap-4 tabular-nums">
                    <span className="flex items-center gap-1.5">
                      <span className="h-0.5 w-2.5 rounded-full" style={{ background: g.fill }} aria-hidden />
                      {g.label}
                    </span>
                    {nf.format(groupCount(bar, g.key))}
                  </li>
                ))}
                {hiBar && highlight ? (
                  <li className="flex items-center justify-between gap-4 tabular-nums">
                    <span className="truncate">{highlight.label}</span>
                    {nf.format(hiBar.total)}
                  </li>
                ) : null}
              </ul>
              <p className="mt-1.5 text-tip-foreground/70">Click to zoom in</p>
            </div>
          ) : null}
          {showAxis && width ? <Axis bus={bus} domain={domain} width={width} /> : null}
        </div>
      </div>
      <p id={`${ids}-summary`} className="sr-only">
        {summary}
      </p>
      <p className="sr-only" aria-live="polite">
        {cursor && bar ? `${describe(bar)}.${cursor.anchor !== cursor.head ? " Range selected." : ""} Enter zooms in.` : ""}
      </p>
    </div>
  );
}
