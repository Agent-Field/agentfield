import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import { cn } from "@/lib/utils";
import type { RunLogHistogram } from "@/services/runLogApi";
import { formatTimeRange } from "./runLogQuery";
import { domainOf, toBars, type Bar } from "./RunTimeline";
import { usePreview, type TimeBus } from "./timeBus";
import { clampDomain, fractionOf, liveEdge, MIN_SPAN, panBy, snapToLive, span, type Domain } from "./timeNavigator";

const STRIP = 28;

/** The whole context at a glance: every bar in one ink, failures as a red tick underneath. */
const OverviewBars = memo(function OverviewBars({ bars, dd, step, width }: { bars: Bar[]; dd: Domain; step: number; width: number }) {
  const max = Math.max(1, ...bars.map((b) => b.total));
  const bw = Math.max(1, (step / span(dd)) * width - (width / bars.length > 3 ? 1 : 0));
  const h = STRIP - 6;
  return (
    <svg width={width} height={STRIP} aria-hidden className="block">
      {bars.map((b) => {
        const x = fractionOf(dd, b.t) * width;
        const bh = b.total ? Math.max(1, (b.total / max) * h) : 0;
        return (
          <g key={b.t}>
            {bh ? <rect x={x} y={h - bh} width={bw} height={bh} fill="hsl(var(--status-success-fill))" fillOpacity={0.7} /> : null}
            {b.down ? <rect x={x} y={h + 2} width={Math.max(2, bw)} height={3} rx={0.5} fill="hsl(var(--status-error-fill))" /> : null}
          </g>
        );
      })}
    </svg>
  );
});

type Drag = { kind: "move" | "from" | "to" | "brush"; x0: number; start: Domain; moved: boolean };

interface RunOverviewProps {
  /** The overview's own span, wider than the window. */
  domain: Domain;
  /** The committed window. */
  window: Domain;
  data: RunLogHistogram | undefined;
  /** Set when the overview's counts failed; the window still works. */
  failed?: boolean;
  bus: TimeBus;
  onCommit: (d: Domain) => void;
  className?: string;
}

function label(t: number, edge: number): string {
  if (edge - t < 60_000) return "Now";
  const d = new Date(t);
  const today = new Date().toDateString() === d.toDateString();
  return today
    ? d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })
    : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

export function RunOverview({ domain, window: win, data, failed = false, bus, onCommit, className }: RunOverviewProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const winRef = useRef<HTMLDivElement>(null);
  const shadeL = useRef<HTMLDivElement>(null);
  const shadeR = useRef<HTMLDivElement>(null);
  const brushRef = useRef<HTMLDivElement>(null);
  const markerRef = useRef<HTMLDivElement>(null);
  const handleL = useRef<HTMLDivElement>(null);
  const handleR = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const drag = useRef<Drag | null>(null);
  const keyTimer = useRef<number | undefined>(undefined);
  const preview = usePreview(bus);
  const shown = preview ?? win;
  const edge = liveEdge(Date.now());

  useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => () => window.clearTimeout(keyTimer.current), []);

  const bars = useMemo(() => toBars(data), [data]);
  const dd = useMemo(() => (data ? domainOf(data) : domain), [data, domain]);
  const step = (data?.bucket_seconds ?? 60) * 1000;

  // The window, its shades and the row marker move by style at frame rate.
  const latest = useRef({ domain, win, width });
  latest.current = { domain, win, width };
  const paint = useCallback(() => {
    const { domain: o, win: w0, width: w } = latest.current;
    if (!w) return;
    const d = bus.getPreview() ?? w0;
    const x0 = Math.max(0, fractionOf(o, d.from) * w);
    const x1 = Math.min(w, fractionOf(o, d.to) * w);
    const el = winRef.current;
    if (el) {
      el.style.transform = `translate3d(${x0.toFixed(1)}px,0,0)`;
      el.style.width = `${Math.max(6, x1 - x0).toFixed(1)}px`;
    }
    if (handleL.current) handleL.current.style.transform = `translate3d(${(x0 - 12).toFixed(1)}px,0,0)`;
    if (handleR.current) handleR.current.style.transform = `translate3d(${(Math.max(x0 + 6, x1) - 12).toFixed(1)}px,0,0)`;
    if (shadeL.current) shadeL.current.style.width = `${x0.toFixed(1)}px`;
    if (shadeR.current) shadeR.current.style.width = `${Math.max(0, w - x1).toFixed(1)}px`;
    const m = markerRef.current;
    const t = bus.getMarker();
    if (m) {
      if (t === null || t < o.from || t > o.to) m.style.opacity = "0";
      else {
        m.style.opacity = "1";
        m.style.transform = `translate3d(${(fractionOf(o, t) * w).toFixed(1)}px,0,0)`;
      }
    }
  }, [bus]);
  useEffect(() => bus.subscribe(paint), [bus, paint]);
  useEffect(paint, [paint, domain, win, width]);

  const msPerPx = width ? span(domain) / width : 0;
  const fracAt = (clientX: number) => {
    const r = trackRef.current!.getBoundingClientRect();
    return Math.min(1, Math.max(0, (clientX - r.left) / r.width));
  };

  const resize = (start: Domain, edgeKey: "from" | "to", t: number): Domain => {
    const now = liveEdge(Date.now());
    if (edgeKey === "from") return { from: Math.min(t, start.to - MIN_SPAN), to: start.to };
    return { from: start.from, to: Math.min(now, Math.max(t, start.from + MIN_SPAN)) };
  };

  const finish = (d: Domain) => {
    const now = liveEdge(Date.now());
    // Within a hair of now, the window snaps to the live edge and follows it.
    onCommit(snapToLive(clampDomain(d, now), now, Math.max(60_000, span(domain) * 0.015)));
  };

  const onPointerDown = (e: ReactPointerEvent, kind: Drag["kind"]) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    trackRef.current!.setPointerCapture(e.pointerId);
    drag.current = { kind, x0: e.clientX, start: bus.getPreview() ?? win, moved: false };
  };
  const onPointerMove = (e: ReactPointerEvent) => {
    const g = drag.current;
    if (!g) return;
    if (!g.moved && Math.abs(e.clientX - g.x0) < 3) return;
    g.moved = true;
    const dt = (e.clientX - g.x0) * msPerPx;
    const now = liveEdge(Date.now());
    if (g.kind === "move") bus.setPreview(panBy(g.start, dt, now));
    else if (g.kind === "from") bus.setPreview(resize(g.start, "from", g.start.from + dt));
    else if (g.kind === "to") bus.setPreview(resize(g.start, "to", g.start.to + dt));
    else {
      const a = domain.from + fracAt(g.x0) * span(domain);
      const b = domain.from + fracAt(e.clientX) * span(domain);
      const el = brushRef.current;
      if (el) {
        const lo = fractionOf(domain, Math.min(a, b)) * width;
        el.style.opacity = "1";
        el.style.transform = `translate3d(${lo.toFixed(1)}px,0,0)`;
        el.style.width = `${(Math.abs(b - a) / msPerPx).toFixed(1)}px`;
      }
    }
  };
  const onPointerUp = (e: ReactPointerEvent) => {
    const g = drag.current;
    drag.current = null;
    if (!g) return;
    if (brushRef.current) brushRef.current.style.opacity = "0";
    if (g.kind === "brush") {
      const a = domain.from + fracAt(g.x0) * span(domain);
      const b = domain.from + fracAt(e.clientX) * span(domain);
      if (!g.moved || Math.abs(b - a) < MIN_SPAN) {
        // A click outside the window centres the window there.
        const s = span(win);
        finish({ from: a - s / 2, to: a + s / 2 });
      } else {
        finish({ from: Math.min(a, b), to: Math.max(a, b) });
      }
      return;
    }
    const p = bus.getPreview();
    if (g.moved && p) finish(p);
    else bus.setPreview(null);
  };

  const nudge = (k: ReactKeyboardEvent, kind: "move" | "from" | "to") => {
    const dir = k.key === "ArrowRight" || k.key === "ArrowUp" ? 1 : k.key === "ArrowLeft" || k.key === "ArrowDown" ? -1 : 0;
    const now = liveEdge(Date.now());
    const base = bus.getPreview() ?? win;
    let next: Domain | null = null;
    if (dir) {
      const by = Math.max(60_000, span(base) * (kind === "move" ? 0.1 : 0.05)) * (k.shiftKey ? 5 : 1) * dir;
      next = kind === "move" ? panBy(base, by, now) : resize(base, kind, (kind === "from" ? base.from : base.to) + by);
    } else if (k.key === "End") {
      next = kind === "from" ? resize(base, "from", base.to - MIN_SPAN) : panBy(base, now - base.to, now);
    } else if (k.key === "Home") {
      next = kind === "to" ? resize(base, "to", base.from + MIN_SPAN) : { from: domain.from, to: domain.from + span(base) };
    }
    if (!next) return;
    k.preventDefault();
    bus.setPreview(next);
    window.clearTimeout(keyTimer.current);
    keyTimer.current = window.setTimeout(() => {
      const p = bus.getPreview();
      if (p) finish(p);
    }, 300);
  };

  const atLive = edge - shown.to < 60_000;
  const valueText = formatTimeRange(new Date(shown.from), new Date(shown.to)) + (atLive ? ", following now" : "");

  return (
    <div className={cn("select-none", className)}>
      <div
        ref={trackRef}
        className="relative touch-none overflow-hidden rounded-md bg-field"
        style={{ height: STRIP }}
        onPointerDown={(e) => onPointerDown(e, "brush")}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={() => {
          drag.current = null;
          bus.setPreview(null);
        }}
      >
        {width && bars.length ? (
          <OverviewBars bars={bars} dd={dd} step={step} width={width} />
        ) : failed ? (
          <p className="flex h-full items-center px-3 text-meta text-muted-foreground">Couldn't count the wider range; the window still moves.</p>
        ) : null}
        <div ref={shadeL} aria-hidden className="pointer-events-none absolute inset-y-0 left-0 bg-background/55" />
        <div ref={shadeR} aria-hidden className="pointer-events-none absolute inset-y-0 right-0 bg-background/55" />
        <div ref={brushRef} aria-hidden className="pointer-events-none absolute inset-y-0 left-0 bg-foreground/10 opacity-0" />
        <div ref={markerRef} aria-hidden className="pointer-events-none absolute inset-y-0 left-0 w-px bg-foreground opacity-0" />
        <div
          ref={winRef}
          role="slider"
          tabIndex={0}
          aria-label="Time window. Arrows move it, Shift moves further, End jumps to now."
          aria-valuemin={domain.from}
          aria-valuemax={domain.to}
          aria-valuenow={shown.from}
          aria-valuetext={valueText}
          className="absolute inset-y-0 left-0 cursor-grab rounded-md shadow-[inset_0_0_0_1.5px_hsl(var(--foreground)/0.55)] outline-none active:cursor-grabbing focus-visible:shadow-[inset_0_0_0_2px_hsl(var(--ring))]"
          onPointerDown={(e) => onPointerDown(e, "move")}
          onKeyDown={(e) => nudge(e, "move")}
        />
        {(["from", "to"] as const).map((k) => (
          <div
            key={k}
            ref={k === "from" ? handleL : handleR}
            role="slider"
            tabIndex={0}
            aria-label={k === "from" ? "Window start" : "Window end"}
            aria-valuemin={domain.from}
            aria-valuemax={domain.to}
            aria-valuenow={shown[k]}
            aria-valuetext={label(shown[k], edge)}
            className="group/handle absolute inset-y-0 left-0 flex w-6 cursor-ew-resize items-center justify-center outline-none"
            onPointerDown={(e) => onPointerDown(e, k)}
            onKeyDown={(e) => nudge(e, k)}
          >
            <span className="h-4 w-1 rounded-full bg-foreground/70 group-hover/handle:bg-foreground group-focus-visible/handle:bg-ring" />
          </div>
        ))}
      </div>
      <div className="flex h-4 items-center justify-between pt-0.5 text-meta tabular-nums text-muted-foreground" aria-hidden>
        <span>{label(domain.from, edge)}</span>
        <span className="flex items-center gap-1">
          {atLive ? <span className="size-1.5 rounded-full bg-status-info" /> : null}
          {label(domain.to, edge)}
        </span>
      </div>
    </div>
  );
}
