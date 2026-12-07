import { cn } from "@/lib/utils";

/*
 * A trend in a row or a tile: bars on one scale, never a line, so a slice with nothing in it reads as "none" (a
 * 1px baseline) instead of a line drawn through it. Failures, when given, stack on top in the error fill, the same
 * way the run histogram stacks them. Real counts only; the label says every value for screen readers and on hover.
 */
export function Sparkline({
  data,
  failed,
  height = 16,
  tone = "neutral",
  stretch,
  label,
  className,
}: {
  data: number[];
  /** Of each slice, how many failed; drawn on top of the slice in the error fill. */
  failed?: number[];
  height?: number;
  /** neutral: the ink at low strength; ok: the success fill; identity: the node's own hue (set by a NodeAvatar style). */
  tone?: "neutral" | "ok" | "identity";
  /** Bars widen to fill the parent instead of keeping 3px. */
  stretch?: boolean;
  label: string;
  className?: string;
}) {
  const max = Math.max(1, ...data);
  return (
    <span
      role="img"
      aria-label={label}
      title={label}
      className={cn("af-spark", stretch && "af-spark-stretch", className)}
      data-tone={tone}
      style={{ height }}
    >
      {data.map((v, i) => {
        const h = v > 0 ? Math.max(2, Math.round((v / max) * height)) : 1;
        const f = Math.min(v, failed?.[i] ?? 0);
        const fh = f > 0 ? Math.max(2, Math.round((f / v) * h)) : 0;
        return (
          <span key={i} aria-hidden className="af-spark-bar" data-empty={v > 0 ? undefined : true} style={{ height: h }}>
            {fh ? <span className="af-spark-fail" style={{ height: fh }} /> : null}
          </span>
        );
      })}
    </span>
  );
}

/** "125 calls in the last 24 hours, by 2-hour slice: 10, 12, …" for the label. */
export function sparkLabel(data: number[], unit: string, window: string, slice: string): string {
  const total = data.reduce((a, b) => a + b, 0);
  if (!total) return `No ${unit} in the ${window}`;
  return `${total.toLocaleString()} ${unit} in the ${window}, by ${slice}: ${data.join(", ")}`;
}
