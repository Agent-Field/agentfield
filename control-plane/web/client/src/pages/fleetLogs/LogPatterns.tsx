import { Fragment } from "react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { Sparkline } from "@/components/kit/Sparkline";
import { EmptyState, ErrorState, SkelRows } from "@/components/kit/Kit";
import { cn } from "@/lib/utils";
import type { LogPatterns as Patterns, LogPattern } from "@/services/logsApi";
import { formatAge } from "./logsQuery";
import { LevelMark } from "./LogLevel";

const nf = new Intl.NumberFormat();

/** A masked message with its masks drawn quiet, so the fixed words carry the eye. */
function PatternText({ text }: { text: string }) {
  const parts = text.split("…");
  return (
    <>
      {parts.map((p, i) => (
        <Fragment key={i}>
          {i > 0 ? <span className="rounded bg-press px-0.5 text-muted-foreground">…</span> : null}
          {p}
        </Fragment>
      ))}
    </>
  );
}

function worst(p: LogPattern): string {
  if (p.levels.error) return "error";
  if (p.levels.warn) return "warn";
  if (p.levels.info) return "info";
  return "debug";
}

/**
 * The window's lines grouped by masked message: ids, numbers and hashes become "…", with the failure groups'
 * normaliser. Most lines first. A click filters the lines to the pattern.
 */
export function LogPatterns({
  data,
  loading,
  error,
  now,
  onPick,
  onRetry,
}: {
  data: Patterns | undefined;
  loading: boolean;
  error?: string;
  now: number;
  onPick: (p: LogPattern) => void;
  onRetry: () => void;
}) {
  if (error && !data) return <ErrorState title="Patterns didn't load" reason={error} onRetry={onRetry} />;
  if (loading && !data) return <SkelRows count={10} label="Grouping lines" />;
  if (!data || data.patterns.length === 0) return <EmptyState title="No lines to group" />;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <p className="m-0 mb-1.5 px-2 text-meta text-muted-foreground" role="status">
        {data.exact ? `${nf.format(data.sampled)} lines` : `From newest ${nf.format(data.sampled)} lines`} · {nf.format(data.patterns.length)} patterns
      </p>
      <div className="min-h-0 flex-1 overflow-auto rounded-panel bg-well py-1 [overscroll-behavior:contain]">
        <table className="w-full table-fixed border-collapse text-meta">
          <thead className="sticky top-0 z-[1] bg-well text-left text-muted-foreground">
            <tr className="h-7">
              <th className="w-20 px-2 text-right font-normal">Lines</th>
              <th className="px-2 font-normal">Pattern</th>
              <th className="w-28 px-2 font-normal">Over time</th>
              <th className="w-24 px-2 font-normal">Nodes</th>
              <th className="w-20 px-2 text-right font-normal">First</th>
              <th className="w-20 px-2 text-right font-normal">Last</th>
            </tr>
          </thead>
          <tbody>
            {data.patterns.map((p) => {
              const lvl = worst(p);
              const errors = p.levels.error ?? 0;
              return (
                <tr
                  key={p.id}
                  tabIndex={0}
                  role="button"
                  aria-label={`${nf.format(p.count)} lines: ${p.pattern}. Show these lines`}
                  onClick={() => onPick(p)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onPick(p);
                    }
                  }}
                  className="h-8 cursor-default outline-none [@media(hover:hover)]:hover:bg-accent focus-visible:shadow-[inset_0_0_0_1.5px_hsl(var(--ring))]"
                >
                  <td className="af-figure px-2 text-right text-foreground">{nf.format(p.count)}</td>
                  <td className="px-2">
                    <span className="flex min-w-0 items-center gap-2">
                      <LevelMark level={lvl} />
                      <span className={cn("min-w-0 truncate font-mono", lvl === "error" ? "text-status-error" : "text-foreground")} title={p.example}>
                        <PatternText text={p.pattern} />
                      </span>
                      {errors && errors < p.count ? <span className="af-figure shrink-0 text-status-error">{nf.format(errors)} err</span> : null}
                    </span>
                  </td>
                  <td className="px-2">
                    <Sparkline data={p.spark} stretch height={14} label={`${nf.format(p.count)} lines over the window`} />
                  </td>
                  <td className="px-2">
                    <span className="flex items-center gap-0.5" title={p.nodes.map((n) => `${n.value} ${nf.format(n.count)}`).join(", ")}>
                      {p.nodes.slice(0, 3).map((n) => (
                        <NodeAvatar key={n.value} id={n.value} size="xs" />
                      ))}
                      {p.nodes.length > 3 ? <span className="af-figure text-muted-foreground">+{p.nodes.length - 3}</span> : null}
                    </span>
                  </td>
                  <td className="af-figure px-2 text-right text-muted-foreground" title={p.first_seen}>
                    {formatAge(Date.parse(p.first_seen), now)}
                  </td>
                  <td className="af-figure px-2 text-right text-muted-foreground" title={p.last_seen}>
                    {formatAge(Date.parse(p.last_seen), now)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
