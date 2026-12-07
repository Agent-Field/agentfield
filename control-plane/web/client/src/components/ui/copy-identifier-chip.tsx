"use client";

import { CopyButton } from "@/components/ui/copy-button";
import { cn } from "@/lib/utils";

/** Last `visible` characters, prefixed with an ellipsis — good for long run/workflow ids. */
export function truncateIdTail(id: string, visible: number): string {
  const v = Math.max(1, visible);
  if (id.length <= v) return id;
  return `\u2026${id.slice(-v)}`;
}

/** Middle ellipsis, similar length to legacy header truncation. */
export function truncateIdMiddle(id: string, maxLen = 20): string {
  if (id.length <= maxLen) return id;
  const keep = Math.floor((maxLen - 1) / 2);
  return `${id.slice(0, keep + 2)}\u2026${id.slice(-keep)}`;
}

export interface CopyIdentifierChipProps {
  /** Optional short field label (e.g. Run, Flow). Rendered as a micro caption. */
  label?: string;
  value: string | undefined;
  tooltip: string;
  copiedTooltip?: string;
  noValueMessage?: string;
  noValueTitle?: string;
  /** Used when `formatDisplay` is omitted. */
  idTailVisible?: number;
  formatDisplay?: (value: string) => string;
  className?: string;
}

/**
 * Inline identifier + copy control for page headers and toolbars.
 * One visual system: calm border, xs mono id, compact copy affordance.
 */
export function CopyIdentifierChip({
  label,
  value,
  tooltip,
  copiedTooltip = "Copied!",
  noValueMessage,
  noValueTitle,
  idTailVisible = 6,
  formatDisplay,
  className,
}: CopyIdentifierChipProps) {
  if (!value) {
    if (!noValueMessage) return null;
    return (
      <span
        className="text-meta text-faint"
        title={noValueTitle}
      >
        {noValueMessage}
      </span>
    );
  }

  const idDisplay =
    formatDisplay?.(value) ?? truncateIdTail(value, idTailVisible);

  const titleText = label ? `${label}: ${value}` : value;

  return (
    <div
      className={cn(
        "group/id inline-flex h-6 max-w-full items-center gap-1 rounded-md pl-1.5 pr-0.5 transition-colors duration-fill ease-lang hover:bg-accent",
        !label && "pl-1.5",
        className
      )}
      title={titleText}
    >
      {label ? (
        <span className="shrink-0 select-none text-meta text-muted-foreground">
          {label}
        </span>
      ) : null}
      <span
        className="min-w-0 truncate font-mono text-meta leading-none text-ink-2"
        title={value}
      >
        {idDisplay}
      </span>
      <CopyButton
        value={value}
        tooltip={tooltip}
        copiedTooltip={copiedTooltip}
        variant="ghost"
        size="icon"
        title={value}
        className="size-5 shrink-0 rounded-md text-faint hover:bg-press hover:text-foreground group-hover/id:text-muted-foreground [&_svg]:size-3"
      />
    </div>
  );
}
