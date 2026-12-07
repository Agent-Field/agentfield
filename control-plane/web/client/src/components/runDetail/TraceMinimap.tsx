import { memo, useMemo, useRef, type KeyboardEvent, type PointerEvent } from "react";
import { cn } from "@/lib/utils";
import { useFrameCoalesced } from "./frame";
import { BAD, LIVE, formatOffset, type TimeAxis, type TraceModel } from "./traceModel";

/** Smallest window, as a share of the axis: about 1/200th, so a 1 s call in an 11-minute run can fill the plot. */
const MIN_WINDOW = 0.005;
const LANES = 6;
const LANE_H = 5;

export interface TraceMinimapProps {
  model: TraceModel;
  axis: TimeAxis;
  view: [number, number];
  onView: (view: [number, number]) => void;
  selectedId: string | null;
  hoveredId: string | null;
  className?: string;
}

function clampView(a: number, b: number): [number, number] {
  let w = Math.max(MIN_WINDOW, Math.min(1, b - a));
  let from = Math.max(0, Math.min(1 - w, a));
  if (w >= 1) {
    w = 1;
    from = 0;
  }
  return [from, from + w];
}

/**
 * The whole run at a glance, one lane per depth, on the same axis as the plot below it. Drag across it to zoom
 * the plot to that stretch; drag the window to pan it; double-click to see the whole run again. The selected
 * and pointed-at calls are marked, so a row in the tree can always be found in time.
 */
export function TraceMinimap({ model, axis, view, onView, selectedId, hoveredId, className }: TraceMinimapProps) {
  const ref = useRef<HTMLDivElement>(null);
  // A drag can report several positions a frame; zooming re-lays the whole plot, so apply one per frame.
  const onViewFrame = useFrameCoalesced(onView);
  const drag = useRef<{ mode: "new" | "pan" | "from" | "to"; anchor: number; start: [number, number] } | null>(null);
  const lanes = Math.min(LANES, model.maxDepth + 1);
  const height = lanes * LANE_H + (lanes - 1) * 2;

  const frac = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    return Math.max(0, Math.min(1, (clientX - r.left) / Math.max(1, r.width)));
  };

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const f = frac(e.clientX);
    const r = ref.current!.getBoundingClientRect();
    const edge = 6 / Math.max(1, r.width);
    const [a, b] = view;
    const zoomed = b - a < 0.999;
    let mode: "new" | "pan" | "from" | "to" = "new";
    if (zoomed && Math.abs(f - a) <= edge) mode = "from";
    else if (zoomed && Math.abs(f - b) <= edge) mode = "to";
    else if (zoomed && f > a && f < b) mode = "pan";
    drag.current = { mode, anchor: f, start: view };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d) return;
    const f = frac(e.clientX);
    const [a, b] = d.start;
    if (d.mode === "pan") onViewFrame(clampView(a + (f - d.anchor), b + (f - d.anchor)));
    else if (d.mode === "from") onViewFrame(clampView(Math.min(f, b - MIN_WINDOW), b));
    else if (d.mode === "to") onViewFrame(clampView(a, Math.max(f, a + MIN_WINDOW)));
    else if (Math.abs(f - d.anchor) > 0.004) onViewFrame(clampView(Math.min(f, d.anchor), Math.max(f, d.anchor)));
  };
  const onPointerUp = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    const f = frac(e.clientX);
    // A click (no drag) outside the window moves the window there, keeping its width.
    if (d.mode === "new" && Math.abs(f - d.anchor) <= 0.004) {
      const w = view[1] - view[0];
      if (w < 0.999) onView(clampView(f - w / 2, f + w / 2));
    }
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const [a, b] = view;
    const w = b - a;
    const mid = (a + b) / 2;
    const step = Math.max(MIN_WINDOW, w * 0.1);
    switch (e.key) {
      case "ArrowLeft":
        e.preventDefault();
        onView(clampView(a - step, b - step));
        break;
      case "ArrowRight":
        e.preventDefault();
        onView(clampView(a + step, b + step));
        break;
      case "+":
      case "=":
        e.preventDefault();
        onView(clampView(mid - w / 3, mid + w / 3));
        break;
      case "-":
      case "_":
        e.preventDefault();
        onView(clampView(mid - w * 0.75, mid + w * 0.75));
        break;
      case "0":
      case "Escape":
        if (w < 0.999) {
          e.preventDefault();
          onView([0, 1]);
        }
        break;
    }
  };

  const [a, b] = view;
  const zoomed = b - a < 0.999;
  const fromLabel = formatOffset(axis.t(a) - model.startMs);
  const toLabel = formatOffset(axis.t(b) - model.startMs);
  const sel = selectedId ? model.byId.get(selectedId) : undefined;
  const hov = hoveredId && hoveredId !== selectedId ? model.byId.get(hoveredId) : undefined;

  return (
    <div className={cn("relative select-none", className)}>
      <div
        ref={ref}
        role="slider"
        tabIndex={0}
        aria-label="Time window"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(a * 100)}
        aria-valuetext={zoomed ? `Showing +${fromLabel} to +${toLabel}. Arrow keys move, plus and minus zoom, 0 shows the whole run.` : "Showing the whole run. Plus zooms in."}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onDoubleClick={() => onView([0, 1])}
        onKeyDown={onKeyDown}
        className="relative cursor-crosshair rounded-md bg-well outline-none focus-visible:shadow-[0_0_0_2px_hsl(var(--ring))]"
        style={{ height: height + 8 }}
      >
        <MinimapMarks model={model} axis={axis} lanes={lanes} height={height} />
        {sel ? <Marker model={model} axis={axis} id={sel.id} tone="selected" lanes={lanes} /> : null}
        {hov ? <Marker model={model} axis={axis} id={hov.id} tone="hovered" lanes={lanes} /> : null}
        {zoomed ? (
          <>
            <span className="pointer-events-none absolute inset-y-0 left-0 rounded-l-md bg-background/70" style={{ width: `${a * 100}%` }} />
            <span className="pointer-events-none absolute inset-y-0 right-0 rounded-r-md bg-background/70" style={{ width: `${(1 - b) * 100}%` }} />
            <span
              className="pointer-events-none absolute inset-y-0 cursor-grab rounded-[3px] shadow-[inset_0_0_0_1.5px_hsl(var(--foreground)/0.55)]"
              style={{ left: `${a * 100}%`, width: `${(b - a) * 100}%` }}
            />
          </>
        ) : null}
      </div>
    </div>
  );
}

const MinimapMarks = memo(function MinimapMarks({ model, axis, lanes, height }: { model: TraceModel; axis: TimeAxis; lanes: number; height: number }) {
  // One path per status, so a 10,000-call run is a handful of DOM nodes.
  const paths = useMemo(() => {
    const W = 1000;
    const by: Record<"ok" | "bad" | "live", string[]> = { ok: [], bad: [], live: [] };
    for (const n of model.byId.values()) {
      const lane = Math.min(lanes - 1, n.depth);
      const x0 = axis.x(n.startMs) * W;
      const x1 = Math.max(x0 + 1.5, axis.x(n.endMs) * W);
      const y = 4 + lane * (LANE_H + 2);
      const key = BAD.has(n.status) ? "bad" : LIVE.has(n.status) ? "live" : "ok";
      by[key].push(`M${x0.toFixed(1)} ${y}h${(x1 - x0).toFixed(1)}v${LANE_H}h${(x0 - x1).toFixed(1)}z`);
    }
    return { ok: by.ok.join(""), bad: by.bad.join(""), live: by.live.join("") };
  }, [model, axis, lanes]);
  return (
    <svg aria-hidden className="absolute inset-0 h-full w-full" viewBox={`0 0 1000 ${height + 8}`} preserveAspectRatio="none">
      {axis.segments
        .filter((s) => s.gap)
        .map((s) => (
          <rect key={s.t0} x={s.x0 * 1000} y={0} width={(s.x1 - s.x0) * 1000} height={height + 8} className="fill-rule/50" />
        ))}
      <path d={paths.ok} className="fill-status-success-fill opacity-60" />
      <path d={paths.live} className="fill-status-info-fill" />
      <path d={paths.bad} className="fill-status-error-fill" />
    </svg>
  );
});

function Marker({ model, axis, id, tone, lanes }: { model: TraceModel; axis: TimeAxis; id: string; tone: "selected" | "hovered"; lanes: number }) {
  const n = model.byId.get(id)!;
  const l = axis.x(n.startMs);
  const r = axis.x(n.endMs);
  const lane = Math.min(lanes - 1, n.depth);
  return (
    <span
      aria-hidden
      className={cn(
        "pointer-events-none absolute rounded-[2px]",
        tone === "selected" ? "bg-foreground shadow-[0_0_0_1.5px_hsl(var(--card))]" : "bg-foreground/50",
      )}
      style={{ left: `${l * 100}%`, width: `max(3px, ${(r - l) * 100}%)`, top: 3 + lane * (LANE_H + 2), height: LANE_H + 2 }}
    />
  );
}
