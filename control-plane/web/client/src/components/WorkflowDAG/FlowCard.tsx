import { createContext, memo, useContext } from "react";
import { Handle, Position, useStore } from "@xyflow/react";
import { Plus } from "lucide-react";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { statusGlyph } from "@/components/kit/StatusMark";
import { cn } from "@/lib/utils";

/*
 * One card for every graph: a call, a ×N group of calls, or an agent node on the fleet map.
 *
 * The card is a quiet surface: the kit's node avatar carries identity, the name leads, one muted line carries
 * the agent node and a number. Status speaks only when it is not "fine": a failed or live call gets the kit's
 * status glyph and an error or info ring. A group stacks two sheets behind itself and adds its call count, a
 * duration sparkline and a thin status bar.
 *
 * Far out, a card does not shrink into a dot: below OVERVIEW_ZOOM it keeps only the avatar and the name, drawn
 * at a size that stays readable on screen, so a 700-call run still reads as named steps at fit.
 */

export const CARD_W = 248;
export const CARD_H = { call: 60, group: 96 } as const;
export const OVERVIEW_ZOOM = 0.55;
/** Below this a card is a plain tile: no text can be read, and 700 tiles stay cheap. */
export const FAR_ZOOM = 0.22;

export const GroupToggleContext = createContext<(key: string) => void>(() => {});

export interface FlowCardData extends Record<string, unknown> {
  kind: "call" | "group" | "more" | "fleet";
  key: string;
  /** The agent node: the avatar and the muted line. */
  agent: string;
  title: string;
  /** The muted line after the agent node: a duration, "p95 1.2 s", "49 calls". */
  meta: string;
  status?: string;
  count?: number;
  ok?: number;
  failed?: number;
  timedOut?: number;
  active?: number;
  spark?: number[];
  /** "2 failed", "3.2% failed": said in words, in the error ink. */
  alert?: string;
  badge?: string;
  ring?: "warning";
  isDimmed?: boolean;
  isFocusPrimary?: boolean;
  dir: "LR" | "TB";
}

export function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.floor(ms / 60_000)} m ${Math.round((ms % 60_000) / 1000)} s`;
}

export function humanize(s: string) {
  const t = s.replace(/[_-]+/g, " ").trim();
  return t.charAt(0).toUpperCase() + t.slice(1);
}

// Zoom, bucketed so a wheel spin re-renders cards a few times, not every frame.
const zoomBucket = (s: { transform: [number, number, number] }) => Math.round(s.transform[2] * 20) / 20;

function Ports({ dir }: { dir: "LR" | "TB" }) {
  const cls = "!h-1 !w-1 !min-h-0 !min-w-0 !border-0 !bg-transparent !opacity-0 !pointer-events-none";
  return (
    <>
      <Handle type="target" position={dir === "LR" ? Position.Left : Position.Top} className={cls} />
      <Handle type="source" position={dir === "LR" ? Position.Right : Position.Bottom} className={cls} />
    </>
  );
}

function MixBar({ d }: { d: FlowCardData }) {
  const parts = [
    { n: d.ok ?? 0, cls: "bg-status-success/70", label: "succeeded" },
    { n: d.failed ?? 0, cls: "bg-status-error", label: "failed" },
    { n: d.timedOut ?? 0, cls: "bg-status-warning", label: "timed out" },
    { n: d.active ?? 0, cls: "bg-status-info", label: "running" },
  ].filter((p) => p.n > 0);
  return (
    <div className="flex h-[3px] w-full gap-0.5" role="img" aria-label={parts.map((p) => `${p.n} ${p.label}`).join(", ")}>
      {parts.map((p) => (
        <div key={p.label} className={cn("h-full rounded-full", p.cls)} style={{ flexGrow: p.n, flexBasis: 0, minWidth: 3 }} />
      ))}
    </div>
  );
}

function Spark({ values }: { values: number[] }) {
  const max = Math.max(1, ...values);
  const w = 100 / values.length;
  return (
    <svg viewBox="0 0 100 14" preserveAspectRatio="none" className="h-3.5 w-full text-foreground/25" aria-hidden>
      {values.map((v, i) => {
        const h = Math.max(1, (v / max) * 14);
        return <rect key={i} x={i * w + w * 0.18} width={w * 0.64} y={14 - h} height={h} rx={Math.min(1, w * 0.3)} fill="currentColor" />;
      })}
    </svg>
  );
}

export const FlowCard = memo(({ data, selected }: { data: FlowCardData; selected?: boolean }) => {
  const zoom = useStore(zoomBucket);
  const toggle = useContext(GroupToggleContext);
  const many = data.kind === "group" || data.kind === "more";
  const glyph = data.status ? statusGlyph(data.status) : null;
  const quiet = !data.status || data.status === "succeeded";
  const bad = !!data.alert || (data.status != null && (data.status === "failed" || data.status === "timeout"));
  const h = many ? CARD_H.group : CARD_H.call;

  // Ring: selection first, then failure, then live, then the fleet's "depends on it".
  const ring = selected
    ? "0 0 0 2px hsl(var(--foreground) / 0.75)"
    : data.isFocusPrimary
      ? "0 0 0 2px hsl(var(--foreground) / 0.35)"
      : bad
        ? "0 0 0 1px hsl(var(--status-error) / 0.55)"
        : data.status === "running"
          ? "0 0 0 1px hsl(var(--status-info) / 0.55)"
          : data.ring === "warning"
            ? "0 0 0 2px hsl(var(--status-warning) / 0.6)"
            : "0 0 0 1px hsl(var(--border))";


  if (zoom < FAR_ZOOM) {
    return (
      <div className="relative" style={{ width: CARD_W, height: h }} title={`${data.title} · ${data.agent}`}>
        <Ports dir={data.dir} />
        <div
          className={cn("h-full w-full rounded-[var(--radius-panel)]", bad ? "bg-status-error/25" : "bg-card")}
          style={{ opacity: data.isDimmed ? 0.3 : 1, boxShadow: selected ? "0 0 0 6px hsl(var(--foreground) / 0.75)" : bad ? "0 0 0 4px hsl(var(--status-error) / 0.7)" : "0 0 0 3px hsl(var(--border))" }}
        />
      </div>
    );
  }

  if (zoom < OVERVIEW_ZOOM) {
    // Overview: avatar and name at a size that survives the zoom (capped so a far view does not overlap).
    // Counter-scale the type so it lands near 10–12 px on screen; capped so names still fit the card.
    const s = Math.min(1 / zoom, 1.8);
    const av = 24 * Math.min(s, 1.5);
    return (
      <div className="relative flex items-center" style={{ width: CARD_W, height: h, opacity: data.isDimmed ? 0.3 : 1 }} title={`${data.title} · ${data.agent}`}>
        <Ports dir={data.dir} />
        {many ? (
          <div className="absolute inset-x-3 -top-1 h-full rounded-[var(--radius-panel)] bg-card shadow-[0_0_0_1px_hsl(var(--border))]" aria-hidden />
        ) : null}
        <div
          className="relative flex h-full w-full items-center gap-2 rounded-[var(--radius-panel)] bg-card px-3"
          style={{ boxShadow: `${selected ? "0 0 0 2px hsl(var(--foreground) / 0.75)" : bad ? "0 0 0 1.5px hsl(var(--status-error) / 0.7)" : "0 0 0 1px hsl(var(--border))"}` }}
        >
          <span className="relative shrink-0" style={{ width: av, height: av }}>
            <span className="absolute left-0 top-0 origin-top-left" style={{ transform: `scale(${av / 24})` }}>
              <NodeAvatar id={data.agent} size="md" />
            </span>
          </span>
          {/* Two lines before an ellipsis: at overview zoom the type is large, and one line held only ~9 characters. */}
          <span
            className="line-clamp-2 min-w-0 flex-1 break-words font-semibold text-foreground"
            style={{ fontSize: 13 * s, lineHeight: 1.12 }}
          >
            {data.title}
          </span>
          {many && data.count ? (
            <span className={cn("shrink-0 font-mono font-medium tabular-nums leading-none", bad ? "text-status-error" : "text-muted-foreground")} style={{ fontSize: 12 * s }}>
              ×{data.count}
            </span>
          ) : null}
        </div>
      </div>
    );
  }

  return (
    <div className="group/card relative" style={{ width: CARD_W, height: h }}>
      <Ports dir={data.dir} />
      {many ? (
        // A deck: two sheets behind, narrower each step, so "more than one" reads without a label.
        <>
          {/* On hover the deck fans out a little: the count made physical. Transform only, so it stays cheap. */}
          <div className="absolute inset-x-4 -top-[6px] h-full rounded-[var(--radius-panel)] bg-card shadow-[0_0_0_1px_hsl(var(--border)/0.7)] transition-transform duration-150 ease-out motion-safe:group-hover/card:-translate-y-[6px] motion-safe:group-hover/card:scale-x-[0.97]" style={{ opacity: data.isDimmed ? 0.3 : 1 }} aria-hidden />
          <div className="absolute inset-x-2 -top-[3px] h-full rounded-[var(--radius-panel)] bg-card shadow-[0_0_0_1px_hsl(var(--border))] transition-transform duration-150 ease-out motion-safe:group-hover/card:-translate-y-[3px]" style={{ opacity: data.isDimmed ? 0.3 : 1 }} aria-hidden />
        </>
      ) : null}
      <div
        className="relative flex h-full cursor-pointer flex-col rounded-[var(--radius-panel)] bg-card px-3 py-2.5 text-card-foreground transition-[opacity,box-shadow] duration-150 ease-out"
        style={{ opacity: data.isDimmed ? 0.32 : 1, boxShadow: `${ring}, 0 1px 2px hsl(0 0% 0% / 0.05), 0 6px 16px -8px hsl(0 0% 0% / 0.14)` }}
      >
        <div className="flex items-center gap-2.5">
          <NodeAvatar id={data.agent} size="md" />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5">
              <span className="min-w-0 flex-1 truncate text-[13px] font-semibold leading-4 text-foreground" title={data.title}>
                {data.title}
              </span>
              {many && data.count ? <span className="shrink-0 font-mono text-[12px] font-medium tabular-nums leading-4 text-foreground">×{data.count.toLocaleString()}</span> : null}
              {!many && glyph && !quiet ? (
                <glyph.icon className={cn("size-3.5 shrink-0", glyph.ink, glyph.spins && "motion-safe:animate-spin")} strokeWidth={glyph.strokeWidth} aria-label={data.status} />
              ) : null}
              {data.badge ? <span className="shrink-0 rounded-full bg-field px-1.5 text-[11px] leading-4 text-muted-foreground">{data.badge}</span> : null}
            </div>
            <div className="mt-0.5 flex items-center gap-1.5 text-[12px] leading-4 text-muted-foreground">
              {/* The fleet's cards are agent nodes: their name is the title, so the line carries only the figures. */}
              {data.agent !== data.title ? <span className="truncate">{data.agent}</span> : null}
              {data.meta ? (
                <>
                  {data.agent !== data.title ? <span aria-hidden>·</span> : null}
                  <span className="shrink-0 font-mono tabular-nums">{data.meta}</span>
                </>
              ) : null}
              {data.alert ? <span className="ml-auto shrink-0 font-medium tabular-nums text-status-error">{data.alert}</span> : null}
            </div>
          </div>
        </div>
        {many ? (
          <div className="mt-auto flex items-end gap-2">
            <div className="min-w-0 flex-1 space-y-1.5">
              {data.spark?.length ? <Spark values={data.spark} /> : null}
              <MixBar d={data} />
            </div>
            {data.kind === "group" ? (
              <button
                type="button"
                className="nodrag nopan -mb-1 -mr-1.5 grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground transition-colors duration-150 hover:bg-field hover:text-foreground active:scale-[0.96]"
                onClick={(e) => {
                  e.stopPropagation();
                  toggle(data.key);
                }}
                aria-label={`Show the ${data.count} ${data.title} calls one by one`}
                title="Show each call"
              >
                <Plus className="size-4" aria-hidden />
              </button>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
});
FlowCard.displayName = "FlowCard";

/** A packed fan-out: one quiet panel holding the grid of calls, labelled with how many and which reasoners. */
const fineZoom = (s: { transform: [number, number, number] }) => Math.round(s.transform[2] * 100) / 100;

export const FlowBlock = memo(({ data }: { data: { calls: number; failed: number; names: string[]; isDimmed?: boolean; dir: "LR" | "TB" } }) => {
  const zoom = useStore(fineZoom);
  const far = zoom < FAR_ZOOM;
  const s = zoom < OVERVIEW_ZOOM ? Math.min(1 / zoom, 2.4) : 1;
  const names = `${data.names.slice(0, 3).join(", ")}${data.names.length > 3 ? ` +${data.names.length - 3}` : ""}`;
  return (
    <div className="relative h-full w-full rounded-[var(--radius-big)] bg-foreground/[0.035] shadow-[inset_0_0_0_1px_hsl(var(--border)/0.8)]" style={{ opacity: data.isDimmed ? 0.35 : 1 }}>
      <Ports dir={data.dir} />
      {far ? null : (
        <div className="flex items-baseline gap-1.5 truncate px-3.5 pt-1.5 text-muted-foreground" style={{ fontSize: 12 * s, lineHeight: 1.4 }}>
          <span className="font-medium tabular-nums text-foreground">{data.calls.toLocaleString()} calls</span>
          <span className="truncate">{names}</span>
          {data.failed ? <span className="ml-auto shrink-0 font-medium tabular-nums text-status-error">{data.failed} failed</span> : null}
        </div>
      )}
    </div>
  );
});
FlowBlock.displayName = "FlowBlock";

type BlockNode = { id: string; type?: string; position: { x: number; y: number }; width?: number; height?: number; data: Record<string, unknown> };
const viewport = (s: { transform: [number, number, number] }) => s.transform;

/**
 * Zoomed far out, a block names what it holds at reading size. Drawn over the pane in screen space, not inside
 * the zoomed canvas: Chrome rasterises a canvas this large at reduced scale, which smears any text drawn in it.
 */
export const BlockLabels = memo(({ nodes }: { nodes: BlockNode[] }) => {
  const [tx, ty, zoom] = useStore(viewport);
  if (zoom >= FAR_ZOOM) return null;
  const blocks = nodes.filter((n) => n.type === "block");
  if (!blocks.length) return null;
  return (
    <div className="pointer-events-none absolute inset-0 z-[4] overflow-hidden" aria-hidden>
      {blocks.map((n) => {
        const d = n.data as { calls: number; failed: number; names: string[]; isDimmed?: boolean };
        const w = (n.width ?? 0) * zoom;
        const h = (n.height ?? 0) * zoom;
        if (w < 72 || h < 32) return null;
        const names = `${d.names.slice(0, 2).join(", ")}${d.names.length > 2 ? ` +${d.names.length - 2}` : ""}`;
        return (
          <div
            key={n.id}
            className="absolute flex -translate-x-1/2 -translate-y-1/2 flex-col items-center rounded-[var(--radius-panel)] bg-card px-2.5 py-1 text-center shadow-[0_0_0_1px_hsl(var(--border)),0_1px_2px_hsl(var(--foreground)/0.06)]"
            style={{ left: tx + n.position.x * zoom + w / 2, top: ty + n.position.y * zoom + h / 2, maxWidth: Math.max(72, w - 8), opacity: d.isDimmed ? 0.35 : 1 }}
          >
            <span className="whitespace-nowrap text-[12px] font-semibold leading-4 tabular-nums text-foreground">
              {d.calls.toLocaleString()} calls{d.failed ? <span className="text-status-error"> · {d.failed} failed</span> : null}
            </span>
            {w >= 120 ? <span className="max-w-full truncate text-[11px] leading-4 text-muted-foreground">{names}</span> : null}
          </div>
        );
      })}
    </div>
  );
});
BlockLabels.displayName = "BlockLabels";
