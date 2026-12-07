import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { cn } from "@/lib/utils";

/*
 * A value with a copy action: a quiet chip with its label, the value in monospace (truncated, whole in the hover)
 * and a copy glyph that turns into a check once copied. `bare` drops the label and value: just the glyph.
 */
export function CopyChip({ label, value, display, bare, className }: { label: string; value?: string; display?: string; bare?: boolean; className?: string }) {
  const [done, setDone] = useState(false);
  if (!value) return null;
  const copy = () =>
    void navigator.clipboard?.writeText(value).then(() => {
      setDone(true);
      globalThis.setTimeout(() => setDone(false), 1500);
    });
  const glyph = done ? <Check aria-hidden className="size-3 shrink-0 text-status-success" /> : <Copy aria-hidden className="size-3 shrink-0 text-muted-foreground group-hover:text-foreground" />;
  if (bare) {
    return (
      <button type="button" className={cn("group inline-flex size-6 shrink-0 items-center justify-center rounded-md hover:bg-press", className)} title={`Copy ${label}`} aria-label={`Copy ${label}`} onClick={copy}>
        {glyph}
      </button>
    );
  }
  return (
    <button
      type="button"
      className={cn("group inline-flex h-6 min-w-0 max-w-[15rem] items-center gap-1.5 rounded-md bg-field px-2 text-meta hover:bg-press", className)}
      title={`Copy ${label}: ${value}`}
      aria-label={`Copy ${label}`}
      onClick={copy}
    >
      <span className="shrink-0 text-muted-foreground">{label}</span>
      <span className="min-w-0 truncate font-mono text-foreground">{display ?? value}</span>
      {glyph}
    </button>
  );
}
