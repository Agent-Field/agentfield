import type { ReactNode } from "react";
import { Link } from "react-router";
import type { LucideIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import type { StatusTone } from "./StatusMark";

/*
 * One metric as a tile (dataviz stat-tile contract): a glyph in its tone's tint and a short label, the value, an
 * optional change against a named period, and an optional trend from real counts under it. Sits in a <dl> grid of
 * tiles (StatTiles). `to` makes the whole tile open the place the number comes from.
 */
export function StatTile({
  icon: Icon,
  label,
  value,
  unit,
  delta,
  tone = "neutral",
  alert,
  trend,
  to,
  title,
  quiet,
}: {
  icon: LucideIcon;
  label: ReactNode;
  value: ReactNode;
  /** A unit set smaller after the value ("ms", "%"). */
  unit?: ReactNode;
  delta?: ReactNode;
  /** The glyph's tint: what the number is about (failures error, in flight info…). */
  tone?: StatusTone;
  /** The value itself is bad now: it turns the error ink. */
  alert?: boolean;
  trend?: ReactNode;
  to?: string;
  title?: string;
  /** Draw it small and grey: nothing to look at. Defaults to on when the value is zero and nothing is alert. */
  quiet?: boolean;
}) {
  const isQuiet = quiet ?? (!alert && (value === 0 || value === "0" || value === "0%"));
  const body = (
    <>
      <dt className="af-tile-label">
        <span className="af-tile-glyph" data-tone={tone}>
          <Icon aria-hidden />
        </span>
        {to ? (
          <Link to={to} className="af-tile-link truncate" title={title}>
            {label}
          </Link>
        ) : (
          <span className="truncate">{label}</span>
        )}
      </dt>
      <dd className="af-tile-value">
        <span className={cn(alert && "text-status-error")}>
          {value}
          {unit ? <span className="af-tile-unit">{unit}</span> : null}
        </span>
        {delta ? <span className="af-tile-delta">{delta}</span> : null}
      </dd>
      {trend && !isQuiet ? <dd className="af-tile-trend">{trend}</dd> : null}
    </>
  );
  // The label is the link and its hit area covers the tile, so the dt/dd pairs stay direct children of the dl.
  return (
    <div className="af-tile" data-link={to ? true : undefined} data-quiet={isQuiet || undefined} title={to ? undefined : title}>
      {body}
    </div>
  );
}

/** A row of tiles that wraps to two lines on a narrow page; one dl so a screen reader hears label, value pairs. */
export function StatTiles({ children, size, className }: { children: ReactNode; /** sm: a side column's tiles, values at heading size. */ size?: "sm"; className?: string }) {
  return (
    <dl className={cn("af-tiles", className)} data-size={size}>
      {children}
    </dl>
  );
}
