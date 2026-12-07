/**
 * The time navigator's math: a domain is a [from, to) window in epoch ms.
 * Zoom keeps the instant under the pointer still; pan never passes the live
 * edge; a window that reaches the live edge with a preset's span becomes that
 * preset again, so "last 1 h" keeps following now. Pure, so it is tested alone.
 */
import { RANGE_SPANS, type RangeKey, type RunLogQuery } from "./runLogQuery";

export interface Domain {
  from: number;
  to: number;
}

const MIN = 60_000;
const DAY = 24 * 60 * MIN;

/** Five one-minute bars: the rollup counts per minute, so nothing narrower is exact. */
export const MIN_SPAN = 5 * MIN;
export const MAX_SPAN = 90 * DAY;

/** The live edge: the next whole minute, the same end a relative range uses. */
export function liveEdge(now: number): number {
  return Math.ceil((now + 1) / MIN) * MIN;
}

export function span(d: Domain): number {
  return d.to - d.from;
}

/** Keeps a domain's span inside the limits and its end at or before the live edge. */
export function clampDomain(d: Domain, edge: number): Domain {
  let s = Math.min(MAX_SPAN, Math.max(MIN_SPAN, span(d)));
  let to = d.to;
  if (s !== span(d)) {
    const mid = (d.from + d.to) / 2;
    to = mid + s / 2;
  }
  if (to > edge) to = edge;
  s = Math.min(s, MAX_SPAN);
  return { from: to - s, to };
}

/**
 * Zooms by `factor` (above 1 zooms out) around the instant at `anchor`, a
 * fraction 0..1 across the domain. The anchored instant stays under the pointer.
 */
export function zoomAt(d: Domain, factor: number, anchor: number, edge: number): Domain {
  const a = Math.min(1, Math.max(0, anchor));
  const t = d.from + a * span(d);
  const s = Math.min(MAX_SPAN, Math.max(MIN_SPAN, span(d) * factor));
  return clampDomain({ from: t - a * s, to: t + (1 - a) * s }, edge);
}

/** Moves the domain by `deltaMs` (negative is earlier); stops at the live edge. */
export function panBy(d: Domain, deltaMs: number, edge: number): Domain {
  return clampDomain({ from: d.from + deltaMs, to: d.to + deltaMs }, edge);
}

/** A domain within `tolerance` of the live edge snaps onto it. */
export function snapToLive(d: Domain, edge: number, tolerance: number): Domain {
  if (edge - d.to <= tolerance) return { from: edge - span(d), to: edge };
  return d;
}

/** Whole minutes, so the rollup answers it exactly. */
export function roundToMinutes(d: Domain): Domain {
  const from = Math.round(d.from / MIN) * MIN;
  const to = Math.max(from + MIN, Math.round(d.to / MIN) * MIN);
  return { from, to };
}

const PRESETS = Object.entries(RANGE_SPANS) as [Exclude<RangeKey, "custom">, number][];

/**
 * The query for a domain. At the live edge with a preset's span (within 3%)
 * it is that preset, which keeps following now; anything else is a custom range.
 */
export function queryForDomain(q: RunLogQuery, d: Domain, edge: number): RunLogQuery {
  const r = roundToMinutes(d);
  if (edge - r.to < MIN) {
    const preset = PRESETS.find(([, s]) => Math.abs(s - span(r)) / s <= 0.03);
    if (preset) return { ...q, range: preset[0], from: undefined, to: undefined, run: undefined };
  }
  return { ...q, range: "custom", from: new Date(r.from).toISOString(), to: new Date(r.to).toISOString(), run: undefined };
}

/** Overview spans, narrowest first. The overview shows at least six windows of context. */
export const OVERVIEW_SPANS = [60 * MIN, 6 * 60 * MIN, DAY, 7 * DAY, 30 * DAY, 90 * DAY];
const CONTEXT = 6;

/**
 * The overview's domain for a window. It keeps `current` while the window
 * still sits inside it at a readable size, so the overview does not jump under
 * a drag; otherwise it picks the narrowest span with room and puts the window
 * at its right-hand side, ending at the live edge when it can.
 */
export function overviewFor(win: Domain, edge: number, current?: Domain): Domain {
  if (current) {
    const s = span(current);
    const fits = win.from >= current.from && win.to <= current.to;
    const ratio = s / span(win);
    if (fits && ratio >= 3 && ratio <= 400 && current.to <= edge) return current;
  }
  const s = OVERVIEW_SPANS.find((o) => o >= span(win) * CONTEXT) ?? OVERVIEW_SPANS[OVERVIEW_SPANS.length - 1];
  // Leave a fifth of the overview after the window, on a whole unit, but never past now.
  const unit = s >= 7 * DAY ? 6 * 60 * MIN : s >= DAY ? 60 * MIN : 5 * MIN;
  const to = Math.min(edge, Math.ceil(Math.max(win.to + (s - span(win)) * 0.2, win.to) / unit) * unit);
  return { from: Math.min(win.from, to - s), to };
}

/** Bars for a plot this many pixels wide: about one per `px` pixels, at least 12. */
export function barsForWidth(width: number, px = 8): number {
  return Math.max(12, Math.floor(width / px));
}

/** Where an instant falls across a domain, 0..1. */
export function fractionOf(d: Domain, t: number): number {
  return (t - d.from) / span(d);
}

/**
 * The CSS transform that draws a plot rendered for `rendered` as if it showed
 * `preview`: scale about the left edge, then shift. Composite-only, so a drag
 * or a wheel moves the bars at frame rate before the new counts arrive.
 */
export function previewTransform(rendered: Domain, preview: Domain, width: number): string {
  const k = span(rendered) / span(preview);
  const x = ((rendered.from - preview.from) / span(preview)) * width;
  return `translate3d(${x.toFixed(2)}px,0,0) scaleX(${k.toFixed(5)})`;
}

const TICK_STEPS = [MIN, 5 * MIN, 15 * MIN, 30 * MIN, 60 * MIN, 3 * 60 * MIN, 6 * 60 * MIN, 12 * 60 * MIN, DAY, 2 * DAY, 7 * DAY, 14 * DAY];

export interface Tick {
  t: number;
  /** A tick on a local midnight names the day; others name the time. */
  day: boolean;
}

/**
 * Axis ticks on whole local steps, about one per `px` pixels. Steps of a day
 * or more land on local midnight; shorter steps land on local whole minutes.
 */
export function timeTicks(d: Domain, width: number, px = 140): { ticks: Tick[]; step: number } {
  const want = Math.max(2, Math.floor(width / px));
  const step = TICK_STEPS.find((s) => span(d) / s <= want) ?? TICK_STEPS[TICK_STEPS.length - 1];
  const ticks: Tick[] = [];
  const offset = new Date(d.from).getTimezoneOffset() * MIN;
  let t = Math.ceil((d.from - offset) / step) * step + offset;
  if (step >= DAY) {
    const m = new Date(d.from);
    m.setHours(0, 0, 0, 0);
    t = m.getTime();
    while (t < d.from) t += step;
  }
  for (; t < d.to && ticks.length < 40; t += step) {
    const x = new Date(t);
    ticks.push({ t, day: x.getHours() === 0 && x.getMinutes() === 0 });
  }
  return { ticks, step };
}

/** The domain an earlier period of the same length covers, for comparison. */
export function previousPeriod(d: Domain): Domain {
  return { from: d.from - span(d), to: d.from };
}
