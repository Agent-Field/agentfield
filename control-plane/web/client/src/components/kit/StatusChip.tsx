import {
  Check,
  CircleHelp,
  CircleStop,
  Hourglass,
  LoaderCircle,
  PowerOff,
  TriangleAlert,
  Unplug,
  type LucideIcon,
} from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import type { NodeHealth, NodeHealthKey, NodeHealthTone } from "@/utils/nodeHealth";
import { blockedRunTitle, isSucceededWithBlocks, runDisplayStatus } from "@/utils/status";
import { statusChipParts, type StatusTone } from "./StatusMark";

/*
 * State as a glyph, a tint and a short word, never a sentence alone (owner, 2026-12-04). One chip for both kinds of
 * state the control plane shows: a run's status and an agent node's health. Each tone is a 10% tint of its ink, so a
 * page full of states still reads calm, and each state has its own glyph shape, so colour never carries it alone.
 */

export const HEALTH_ICON: Record<NodeHealthKey, LucideIcon> = {
  ready: Check,
  unreachable: Unplug,
  offline: PowerOff,
  degraded: TriangleAlert,
  waiting: Hourglass,
  starting: LoaderCircle,
  stopped: CircleStop,
  unknown: CircleHelp,
};

const HEALTH_TONE: Record<NodeHealthTone, StatusTone> = { ok: "ok", error: "error", warning: "warning", gold: "gold", neutral: "neutral" };

/** Short words for a chip; the full label stays in the title. */
const HEALTH_SHORT: Partial<Record<NodeHealthKey, string>> = { waiting: "Needs approval", unknown: "No report" };

export function StatusChip({
  status,
  blocked,
  health,
  tone,
  icon,
  label,
  count,
  quiet,
  title,
  className,
}: {
  /** A run or call status ("failed", "timeout", …). */
  status?: string | null;
  /**
   * The run's blocked calls (API `blocked_calls`). A succeeded run with any reads "Succeeded with blocks" in the
   * warning tone, titled with the count.
   */
  blocked?: number | null;
  /** An agent node's health from utils/nodeHealth. */
  health?: NodeHealth;
  /** Or say it directly. */
  tone?: StatusTone;
  icon?: LucideIcon;
  label?: ReactNode;
  /** A count after the word ("Failed 3"). */
  count?: ReactNode;
  /** No tint, just the glyph and the word in the tone's ink: for a row where a tinted pill would shout. */
  quiet?: boolean;
  title?: string;
  className?: string;
}) {
  let t: StatusTone = tone ?? "neutral";
  let Icon: LucideIcon | undefined = icon;
  let text: ReactNode = label;
  let spins = false;
  let full = title;
  if (status !== undefined) {
    const shown = runDisplayStatus({ status, blocked_calls: blocked });
    if (blocked && isSucceededWithBlocks(shown)) full = title ?? blockedRunTitle(blocked);
    const p = statusChipParts(shown);
    t = tone ?? p.tone;
    Icon = icon ?? p.icon;
    text = label ?? p.label;
    spins = p.spins;
  } else if (health) {
    t = tone ?? HEALTH_TONE[health.tone];
    Icon = icon ?? HEALTH_ICON[health.key];
    text = label ?? HEALTH_SHORT[health.key] ?? health.label;
    full = title ?? health.label;
    spins = health.key === "starting";
  }
  return (
    <span className={cn("af-status-chip", className)} data-tone={t} data-quiet={quiet || undefined} title={full}>
      {Icon ? (
        <Icon aria-hidden strokeWidth={t === "ok" ? 2.5 : 2} className={cn(spins && "motion-safe:animate-spin [animation-duration:1.6s]")} />
      ) : null}
      {text !== undefined && text !== null && text !== "" ? <span className="truncate">{text}</span> : null}
      {count !== undefined ? <span className="af-figure opacity-80">{count}</span> : null}
    </span>
  );
}
