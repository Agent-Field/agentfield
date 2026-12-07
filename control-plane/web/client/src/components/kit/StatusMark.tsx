import {
  Ban,
  Check,
  CircleDashed,
  CircleHelp,
  CirclePause,
  CircleX,
  Hourglass,
  LoaderCircle,
  ShieldBan,
  TimerOff,
  type LucideIcon,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { getStatusLabel, isSucceededWithBlocks, normalizeExecutionStatus, type CanonicalStatus } from "@/utils/status";

/**
 * One status mark for every surface, in the WorkAF state language (glyphs.css F5): done is a plain check, failed a
 * circled cross, timed out a stopped timer, needs-you gold, running the activity blue, queued a dashed ring, idle and
 * cancelled the muted ink. Each SHAPE differs, so colour never carries the status alone.
 */
/** The tone a status takes on a chip (kit/StatusChip): one tinted family per meaning. */
export type StatusTone = "ok" | "error" | "warning" | "info" | "neutral" | "gold";

const MARK: Record<CanonicalStatus, { icon: LucideIcon; ink: string; fill: string; tone: StatusTone }> = {
  succeeded: { icon: Check, ink: "text-status-success", fill: "bg-status-success-fill", tone: "ok" },
  failed: { icon: CircleX, ink: "text-status-error", fill: "bg-status-error-fill", tone: "error" },
  timeout: { icon: TimerOff, ink: "text-status-warning", fill: "bg-status-warning-fill", tone: "warning" },
  cancelled: { icon: Ban, ink: "text-status-neutral", fill: "bg-status-neutral-fill", tone: "neutral" },
  running: { icon: LoaderCircle, ink: "text-status-info", fill: "bg-status-info-fill", tone: "info" },
  paused: { icon: CirclePause, ink: "text-status-warning", fill: "bg-status-warning-fill", tone: "warning" },
  waiting: { icon: Hourglass, ink: "text-status-warning", fill: "bg-status-warning-fill", tone: "warning" },
  pending: { icon: CircleDashed, ink: "text-status-neutral", fill: "bg-status-neutral-fill", tone: "neutral" },
  queued: { icon: CircleDashed, ink: "text-status-neutral", fill: "bg-status-neutral-fill", tone: "neutral" },
  unknown: { icon: CircleHelp, ink: "text-status-neutral", fill: "bg-status-neutral-fill", tone: "neutral" },
};

/**
 * A run that succeeded with blocked calls (utils/status SUCCEEDED_WITH_BLOCKS): the warning amber, never the success
 * green nor the failed red, and a barred shield, the shape of a call stopped by policy.
 */
const BLOCKS_MARK = { icon: ShieldBan, ink: "text-status-warning", fill: "bg-status-warning-fill", tone: "warning" as StatusTone };

/** The mark for a status, reading the display status succeeded_with_blocks before it normalizes to succeeded. */
function markFor(status?: string | null): { canonical: CanonicalStatus; mark: (typeof MARK)[CanonicalStatus]; blocks: boolean } {
  const canonical = normalizeExecutionStatus(status);
  const blocks = isSucceededWithBlocks(status);
  return { canonical, mark: blocks ? BLOCKS_MARK : MARK[canonical], blocks };
}

/** The chip tone, glyph and words for a run status. */
export function statusChipParts(status?: string | null): { tone: StatusTone; icon: LucideIcon; label: string; spins: boolean } {
  const { canonical, mark } = markFor(status);
  return { tone: mark.tone, icon: mark.icon, label: getStatusLabel(status), spins: canonical === "running" };
}

/** The glyph and ink for a status, for parts that draw the mark themselves (StatusIcon). */
export function statusGlyph(status?: string | null): { icon: LucideIcon; ink: string; strokeWidth: number; spins: boolean } {
  const { canonical, mark, blocks } = markFor(status);
  return { icon: mark.icon, ink: mark.ink, strokeWidth: canonical === "succeeded" && !blocks ? 2.5 : 2, spins: canonical === "running" };
}

/** Tailwind class for a status's chart fill (bars, spans). */
export function statusFillClass(status?: string | null): string {
  return markFor(status).mark.fill;
}

/** Tailwind class for a status's ink (text, glyph). */
export function statusInkClass(status?: string | null): string {
  return markFor(status).mark.ink;
}

export interface StatusMarkProps {
  status?: string | null;
  /** Show the status name beside the glyph. Off in dense rows where a column header names it. */
  label?: boolean;
  /** Stop the running spinner, e.g. a child still "running" inside a run that already ended. */
  still?: boolean;
  size?: "sm" | "md";
  className?: string;
}

export function StatusMark({ status, label = false, still = false, size = "sm", className }: StatusMarkProps) {
  const { canonical, mark, blocks } = markFor(status);
  const { icon: Icon, ink } = mark;
  const text = getStatusLabel(status);
  return (
    <span
      className={cn("inline-flex min-w-0 shrink-0 items-center gap-1.5", ink, className)}
      title={label ? undefined : text}
    >
      <Icon
        aria-hidden
        strokeWidth={canonical === "succeeded" && !blocks ? 2.5 : 2}
        className={cn(
          size === "sm" ? "size-3.5" : "size-4",
          "shrink-0",
          canonical === "running" && !still && "motion-safe:animate-spin [animation-duration:1.6s]",
        )}
      />
      {label ? (
        <span className="truncate text-body font-medium">{text}</span>
      ) : (
        <span className="sr-only">{text}</span>
      )}
    </span>
  );
}
