import { useMemo, useState } from "react";
import { Link } from "react-router";
import { cn } from "@/lib/utils";
import type { RunLogBucket } from "@/services/runLogApi";
import { getStatusLabel, normalizeExecutionStatus } from "@/utils/status";
import { statusFillClass } from "./StatusMark";

/** Stack order, bottom to top: healthy volume first, failures always on top where the eye lands. */
const STACK = ["succeeded", "running", "pending", "queued", "waiting", "paused", "cancelled", "timeout", "failed"];

function rank(status: string): number {
  const i = STACK.indexOf(normalizeExecutionStatus(status));
  return i < 0 ? 2 : i;
}

export interface StatusHistogramProps {
  buckets: RunLogBucket[];
  bucketSeconds: number;
  /** Plot height in px; a token-sized choice per surface. */
  height?: number;
  className?: string;
  /** Build the link a bar opens (e.g. the runs log for that slice). */
  hrefFor?: (bucket: RunLogBucket) => string;
  label: string;
}

function fmtTime(iso: string, seconds: number, spanSeconds = 0): string {
  const d = new Date(iso);
  if (seconds >= 86_400) return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  const time = d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  // A window of half a day or more crosses a date: name the day so both ends never read the same.
  return spanSeconds >= 43_200 ? `${d.toLocaleDateString(undefined, { weekday: "short" })} ${time}` : time;
}

/**
 * Runs over time, stacked by status, every bar on one shared count scale.
 * 2px surface gaps between bars, failures on top, a hover read-out with each
 * status's count, and a text summary for screen readers.
 */
export function StatusHistogram({ buckets, bucketSeconds, height = 72, className, hrefFor, label }: StatusHistogramProps) {
  const [hover, setHover] = useState<number | null>(null);
  const max = useMemo(() => Math.max(1, ...buckets.map((b) => b.total)), [buckets]);
  const total = buckets.reduce((s, b) => s + b.total, 0);
  const failed = buckets.reduce((s, b) => s + (b.counts.failed ?? 0) + (b.counts.timeout ?? 0), 0);
  const hb = hover !== null ? buckets[hover] : null;
  const span = buckets.length * bucketSeconds;

  return (
    <figure className={cn("relative m-0 min-w-0", className)}>
      <figcaption className="sr-only">
        {label}: {total.toLocaleString()} runs, {failed.toLocaleString()} failed or timed out, peak {max.toLocaleString()} per bar.
      </figcaption>
      <div className="flex items-end gap-0.5" style={{ height }} onMouseLeave={() => setHover(null)} aria-hidden>
        {buckets.map((b, i) => {
          const parts = Object.entries(b.counts)
            .filter(([, n]) => n > 0)
            .sort(([a], [z]) => rank(a) - rank(z));
          const h = (b.total / max) * height;
          const bar = (
            <span
              className={cn("flex w-full flex-col-reverse overflow-hidden rounded-t-sm", hover === i && "opacity-80")}
              style={{ height: b.total ? Math.max(2, h) : 0 }}
            >
              {parts.map(([s, n]) => (
                <span key={s} className={cn("w-full shrink-0", statusFillClass(s))} style={{ height: `${(n / b.total) * 100}%` }} />
              ))}
            </span>
          );
          return (
            <span key={b.start} className="flex h-full min-w-0 flex-1 items-end" onMouseEnter={() => setHover(i)}>
              {hrefFor ? (
                <Link to={hrefFor(b)} tabIndex={-1} className="flex h-full w-full items-end">
                  {bar}
                </Link>
              ) : (
                bar
              )}
            </span>
          );
        })}
      </div>
      <div className="mt-1.5 flex justify-between border-t border-border pt-1.5 text-meta text-muted-foreground" aria-hidden>
        <span className="af-figure">{buckets[0] ? fmtTime(buckets[0].start, bucketSeconds, span) : ""}</span>
        <span className="af-figure">{buckets.length ? fmtTime(buckets[buckets.length - 1].start, bucketSeconds, span) : ""}</span>
      </div>
      {hb ? (
        <div
          className="pointer-events-none absolute -top-2 z-10 min-w-36 -translate-y-full rounded-lg bg-tip px-3 py-2 text-meta text-tip-foreground shadow-float"
          style={{ left: `clamp(0px, calc(${((hover! + 0.5) / buckets.length) * 100}% - 4.5rem), calc(100% - 9rem))` }}
        >
          <div className="mb-1 font-medium">
            {fmtTime(hb.start, bucketSeconds, span)} · <span className="af-figure">{hb.total.toLocaleString()}</span> runs
          </div>
          {Object.entries(hb.counts)
            .filter(([, n]) => n > 0)
            .sort(([a], [z]) => rank(z) - rank(a))
            .map(([s, n]) => (
              <div key={s} className="flex items-center justify-between gap-3 opacity-80">
                <span className="flex items-center gap-1.5">
                  <span className={cn("size-2 rounded-sm", statusFillClass(s))} />
                  {getStatusLabel(normalizeExecutionStatus(s))}
                </span>
                <span className="af-figure">{n.toLocaleString()}</span>
              </div>
            ))}
        </div>
      ) : null}
    </figure>
  );
}
