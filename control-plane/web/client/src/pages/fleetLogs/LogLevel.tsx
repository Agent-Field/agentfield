import { cn } from "@/lib/utils";
import { logLevel, type LogLevel } from "@/pages/agentNodes/nodeModel";
import type { TimelineSeries } from "@/pages/runLog/RunTimeline";

/** Text colour per level, the run Logs tab's ink. */
export const LEVEL_INK: Record<LogLevel, string> = {
  error: "text-status-error",
  warn: "text-status-warning",
  info: "text-muted-foreground",
  debug: "text-faint",
};

const LEVEL_DOT: Record<LogLevel, string> = {
  error: "bg-status-error-fill",
  warn: "bg-status-warning-fill",
  info: "bg-status-neutral-fill",
  debug: "border border-line-strong",
};

/** A level as a shape and a colour: error a square, warn a diamond, info and debug dots. Never hue alone. */
export function LevelMark({ level, className }: { level: string; className?: string }) {
  const l = logLevel(level);
  return (
    <span
      aria-hidden
      className={cn(
        "inline-block size-2 shrink-0",
        LEVEL_DOT[l],
        l === "error" ? "rounded-[2px]" : l === "warn" ? "rotate-45 rounded-[1px]" : "rounded-full",
        className,
      )}
    />
  );
}

/** The volume chart's series: info and debug stack up; errors and warnings hang below on their own scale. */
export const LOG_SERIES: TimelineSeries = {
  groups: [
    { key: "info", label: "Info", fill: "hsl(var(--status-neutral-fill))", lane: "up", statuses: ["info"] },
    { key: "debug", label: "Debug", fill: "hsl(var(--rule))", lane: "up", statuses: ["debug"] },
    { key: "error", label: "Error", fill: "hsl(var(--status-error-fill))", lane: "down", statuses: ["error"] },
    { key: "warn", label: "Warn", fill: "hsl(var(--status-warning-fill))", lane: "down", statuses: ["warn"] },
  ],
  other: "info",
  hatch: "error",
  noun: ["line", "lines"],
  downWords: "errors or warnings",
};
