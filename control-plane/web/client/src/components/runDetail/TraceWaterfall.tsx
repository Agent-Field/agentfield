import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { ChevronRight, GitBranch, Network, ShieldAlert, ShieldX } from "lucide-react";
import { cn } from "@/lib/utils";
import { StatusMark, statusFillClass } from "@/components/kit/StatusMark";
import { agentInk } from "./agentInk";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { useFrameCoalesced } from "./frame";
import {
  axisTicks,
  callVersion,
  formatOffset,
  type CallGroup,
  type Refusal,
  type RefusalIndex,
  type CallNode,
  type TimeAxis,
  type TraceModel,
  type TraceRow,
} from "./traceModel";
import { formatDuration } from "@/utils/duration";

/** The dense row of the language (--row-dense-h): a call tree is read like a log. */
export const ROW_PX = 32;
const INDENT_PX = 16;
/** Most member bars a group row draws; past this the group shows its envelope only. */
const GROUP_BARS = 80;

export interface TraceWaterfallProps {
  model: TraceModel;
  axis: TimeAxis;
  rows: TraceRow[];
  /** Visible window of the axis, as fractions [from, to]. */
  view: [number, number];
  selectedId: string | null;
  hoveredId: string | null;
  /** Calls on the critical path, when that highlight is on. */
  critical: Set<string> | null;
  /** Search hits, drawn with a mark; null when there is no search. */
  match: Set<string> | null;
  /** An agent node the reader is pointing at in the legend: other nodes' rows recede. */
  focusAgent: string | null;
  /** The run ended: children still marked running are drawn still. */
  rootTerminal: boolean;
  onSelect: (id: string) => void;
  onHover: (id: string | null) => void;
  onToggleCall: (id: string) => void;
  onToggleGroup: (id: string) => void;
  onNextFailure: (dir: 1 | -1) => void;
  /** Toolbar search, focused by "/". */
  onFocusSearch?: () => void;
  /** Calls the access layer refused or held, by the call that made them. */
  refusals?: RefusalIndex | null;
}

/** The parts of [start, end] not covered by the call's own calls: where it worked (or waited) itself. */
function ownSegments(n: CallNode): [number, number][] {
  if (n.childCover.length === 0) return [[n.startMs, n.endMs]];
  const out: [number, number][] = [];
  let cur = n.startMs;
  for (const [a, b] of n.childCover) {
    if (a > cur) out.push([cur, a]);
    cur = Math.max(cur, b);
  }
  if (n.endMs > cur) out.push([cur, n.endMs]);
  return out;
}

function rowLabel(row: TraceRow): string {
  if (row.kind === "refusal") {
    const r = row.refusal;
    const n = row.members.length;
    return `${r.fn} on ${r.target}, ${n > 1 ? `${n} times ` : ""}${r.kind === "held" ? "held" : "refused"}: ${r.why}`;
  }
  if (row.kind === "group") {
    const g = row.group;
    const bad = g.failed + g.timedOut;
    return `${g.reasoner} on ${g.agent}, ${g.members.length} calls${bad ? `, ${bad} failed` : ""}, typical ${formatDuration(g.p50Ms)}, slowest ${formatDuration(g.maxMs)}`;
  }
  const n = row.node;
  return `${n.step.reasoner_id} on ${n.step.agent_node_id}, ${n.status}, took ${formatDuration(n.endMs - n.startMs)}${
    row.hasChildren && !row.open ? `, ${n.descendants} calls inside` : ""
  }`;
}

/**
 * A run's calls as one tree on one time axis. Each row is a call or a group of repeated calls; the plot column
 * places each call where it started and as long as it ran. Solid is time the call spent itself; the lighter part
 * of a bar is time it spent waiting on its own calls.
 */
export function TraceWaterfall(props: TraceWaterfallProps) {
  const { model, rows, selectedId, onSelect, onToggleCall, onToggleGroup, onHover } = props;
  const scrollRef = useRef<HTMLDivElement>(null);
  const [focusIndex, setFocusIndex] = useState(0);
  const [tip, setTipNow] = useState<Tip | null>(null);
  const setTip = useFrameCoalesced(setTipNow);

  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_PX,
    overscan: 12,
  });

  const indexOf = useMemo(() => {
    const m = new Map<string, number>();
    rows.forEach((r, i) => m.set(r.key, i));
    return m;
  }, [rows]);

  // A selection made elsewhere (the cause line, the graph, a failure step, the URL) scrolls its row into view.
  useEffect(() => {
    if (!selectedId) return;
    const i = indexOf.get(selectedId);
    if (i == null) return;
    setFocusIndex(i);
    virtualizer.scrollToIndex(i, { align: "auto" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId, indexOf]);

  const move = (i: number) => {
    const n = Math.max(0, Math.min(rows.length - 1, i));
    setFocusIndex(n);
    virtualizer.scrollToIndex(n, { align: "auto" });
    const r = rows[n];
    if (r?.kind === "call") onSelect(r.node.id);
    else if (r?.kind === "refusal") onSelect(r.caller.id);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const row = rows[focusIndex];
    if (!row) return;
    const manyBlocks = row.kind === "refusal" && row.members.length > 1;
    const open = row.kind === "group" || manyBlocks ? row.open : row.kind === "call" && row.hasChildren && row.open;
    const canOpen = row.kind === "group" || manyBlocks || (row.kind === "call" && row.hasChildren);
    const toggle = () =>
      row.kind === "group" ? onToggleGroup(row.group.id) : manyBlocks ? onToggleGroup(row.key) : row.kind === "call" ? onToggleCall(row.node.id) : undefined;
    switch (e.key) {
      case "ArrowDown":
      case "j":
        e.preventDefault();
        move(focusIndex + 1);
        break;
      case "ArrowUp":
      case "k":
        e.preventDefault();
        move(focusIndex - 1);
        break;
      case "Home":
        e.preventDefault();
        move(0);
        break;
      case "End":
        e.preventDefault();
        move(rows.length - 1);
        break;
      case "PageDown":
        e.preventDefault();
        move(focusIndex + 10);
        break;
      case "PageUp":
        e.preventDefault();
        move(focusIndex - 10);
        break;
      case "ArrowRight":
        e.preventDefault();
        if (canOpen && !open) toggle();
        else if (canOpen) move(focusIndex + 1);
        break;
      case "ArrowLeft": {
        e.preventDefault();
        if (canOpen && open && row.depth > 0) {
          toggle();
          break;
        }
        // To the row one level up: the enclosing group or parent call.
        for (let i = focusIndex - 1; i >= 0; i--) {
          if (rows[i].depth < row.depth) {
            move(i);
            break;
          }
        }
        break;
      }
      case "Enter":
      case " ":
        e.preventDefault();
        if (canOpen) toggle();
        else if (row.kind === "call") onSelect(row.node.id);
        else onSelect(row.caller.id);
        break;
      case "e":
      case "E":
        e.preventDefault();
        props.onNextFailure(e.shiftKey ? -1 : 1);
        break;
      case "/":
        if (props.onFocusSearch) {
          e.preventDefault();
          props.onFocusSearch();
        }
        break;
    }
  };

  const [v0, v1] = props.view;
  const vw = Math.max(1e-6, v1 - v0);
  const px = (t: number) => (props.axis.x(t) - v0) / vw;
  const ticks = useMemo(() => axisTicks(props.axis, model.startMs, v0, v1), [props.axis, v0, v1, model.startMs]);
  const tickTimes = useMemo(() => ticks.map((x) => x.t), [ticks]);
  // The plot's width in pixels, so a break's label says only what fits inside it.
  const plotRef = useRef<HTMLDivElement>(null);
  const [plotPx, setPlotPx] = useState(0);
  const breakCentres = useMemo(
    () => props.axis.segments.filter((s) => s.gap).map((s) => ((s.x0 + s.x1) / 2 - v0) / vw),
    [props.axis, v0, vw],
  );
  useLayoutEffect(() => {
    const el = plotRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setPlotPx(e.contentRect.width));
    ro.observe(el);
    setPlotPx(el.getBoundingClientRect().width);
    return () => ro.disconnect();
  }, []);

  const activeId = rows[focusIndex] ? `trace-row-${focusIndex}` : undefined;
  const grid = "grid grid-cols-[minmax(15rem,min(var(--tree),46%))_minmax(0,1fr)_5.5rem] items-center";

  return (
    <div className="relative flex h-full min-h-0 min-w-0 flex-col">

        <div className={cn(grid, "h-7 shrink-0 text-meta text-muted-foreground")} aria-hidden>
          <span className="px-2">Call</span>
          <div ref={plotRef} className="relative h-full overflow-hidden">
            {props.axis.segments
              .filter((s) => s.gap && s.x1 > v0 && s.x0 < v1)
              .map((s) => (
                <BreakLabel key={`gap-${s.t0}`} idleMs={s.t1 - s.t0} f0={(s.x0 - v0) / vw} f1={(s.x1 - v0) / vw} plotPx={plotPx} />
              ))}
            {ticks.map(({ t, f, label, anchor }) => {
              if (f < -1e-6 || f > 1 + 1e-6) return null;
              // A tick never sits on a break's mark.
              if (!anchor && plotPx > 0 && breakCentres.some((c) => Math.abs(c - f) * plotPx < 34)) return null;
              // An anchor starts where work resumed, so it reads from the break's edge outward.
              const shift = f > 0.97 ? "-100%" : anchor || f < 0.02 ? "0" : "-50%";
              return (
                <span
                  key={`${anchor ? "a" : "t"}-${t}`}
                  className={cn("af-figure absolute top-1/2 whitespace-nowrap", anchor ? "pl-1 text-foreground" : "")}
                  style={{ left: `${f * 100}%`, transform: `translate(${shift}, -50%)` }}
                >
                  {label}
                </span>
              );
            })}
          </div>
          <span className="px-2 text-right">Took</span>
        </div>

      <div
        ref={scrollRef}
        role="tree"
        id="run-call-tree"
        aria-label={`Calls in this run, ${model.size}`}
        aria-activedescendant={activeId}
        tabIndex={0}
        onKeyDown={onKeyDown}
        onPointerLeave={() => {
          setTip(null);
          onHover(null);
        }}
        className="relative min-h-0 flex-1 overflow-auto outline-none [overscroll-behavior:contain] focus-visible:[&_[data-focused]]:shadow-[inset_0_0_0_1.5px_hsl(var(--ring))]"
      >
        <div style={{ height: virtualizer.getTotalSize(), position: "relative" }}>
          {virtualizer.getVirtualItems().map((v) => {
            const row = rows[v.index];
            if (row.kind === "refusal") {
              return (
                <div key={row.key} className="absolute inset-x-0" style={{ top: v.start, height: ROW_PX }}>
                  <RefusalRowView
                    id={`trace-row-${v.index}`}
                    row={row}
                    grid={grid}
                    model={model}
                    ticks={tickTimes}
                    px={px}
                    axis={props.axis}
                    focused={v.index === focusIndex}
                    onClick={() => {
                      setFocusIndex(v.index);
                      onSelect(row.caller.id);
                    }}
                    onToggle={() => onToggleGroup(row.key)}
                  />
                </div>
              );
            }
            return (
              <div key={row.key} className="absolute inset-x-0" style={{ top: v.start, height: ROW_PX }}>
                <TraceRowView
                  id={`trace-row-${v.index}`}
                  row={row}
                  grid={grid}
                  model={model}
                  ticks={tickTimes}
                  px={px}
                  axis={props.axis}
                  view={props.view}
                  selected={row.kind === "call" && row.node.id === selectedId}
                  hovered={row.kind === "call" && row.node.id === props.hoveredId}
                  focused={v.index === focusIndex}
                  critical={props.critical}
                  matched={row.kind === "call" && !!props.match?.has(row.node.id)}
                  receded={!!props.focusAgent && (row.kind === "group" ? row.group.agent : row.node.step.agent_node_id) !== props.focusAgent}
                  rootTerminal={props.rootTerminal}
                  refused={row.kind === "call" ? (props.refusals?.get(row.node.id)?.length ?? 0) : 0}
                  onClick={() => {
                    setFocusIndex(v.index);
                    if (row.kind === "call") onSelect(row.node.id);
                    else onToggleGroup(row.group.id);
                  }}
                  onToggle={() => (row.kind === "group" ? onToggleGroup(row.group.id) : onToggleCall(row.node.id))}
                  onPointerMove={(e) => {
                    const box = scrollRef.current!.getBoundingClientRect();
                    setTip({ row, x: e.clientX - box.left, w: box.width, y: v.start - scrollRef.current!.scrollTop + ROW_PX + 28 });
                    if (row.kind === "call") onHover(row.node.id);
                  }}
                />
              </div>
            );
          })}
        </div>
      </div>
      {tip ? <TraceTip tip={tip} model={model} /> : null}
    </div>
  );
}

type CallOrGroupRow = Exclude<TraceRow, { kind: "refusal" }>;

interface RowViewProps {
  id: string;
  row: CallOrGroupRow;
  grid: string;
  model: TraceModel;
  axis: TimeAxis;
  view: [number, number];
  ticks: number[];
  px: (t: number) => number;
  selected: boolean;
  hovered: boolean;
  focused: boolean;
  critical: Set<string> | null;
  matched: boolean;
  receded: boolean;
  rootTerminal: boolean;
  /** Calls this one made that the access layer refused or held. */
  refused: number;
  onClick: () => void;
  onToggle: () => void;
  onPointerMove: (e: PointerEvent<HTMLDivElement>) => void;
}

const TraceRowView = memo(function TraceRowView(p: RowViewProps) {
  const { row, model } = p;
  const isGroup = row.kind === "group";
  const agent = isGroup ? row.group.agent : row.node.step.agent_node_id;
  const ink = agentInk(model, agent);
  const canOpen = isGroup || row.hasChildren;
  const open = isGroup ? row.open : row.open;
  const onPath = !p.critical || (isGroup ? row.group.members.some((m) => p.critical!.has(m.id)) : p.critical.has(row.node.id));
  const status = isGroup ? (row.group.failed ? "failed" : row.group.timedOut ? "timeout" : row.group.active ? "running" : "succeeded") : row.node.status;
  const still = p.rootTerminal && status === "running";
  const indent = row.depth * INDENT_PX;

  return (
    <div
      id={p.id}
      role="treeitem"
      aria-level={row.depth + 1}
      aria-selected={p.selected}
      aria-expanded={canOpen ? open : undefined}
      aria-label={rowLabel(row)}
      onClick={p.onClick}
      onPointerMove={p.onPointerMove}
      data-focused={p.focused || undefined}
      className={cn(
        p.grid,
        "group/row h-full cursor-default select-none rounded-lg text-body transition-[background-color,opacity] duration-fill ease-lang motion-reduce:transition-none",
        p.selected ? "bg-press" : p.hovered ? "bg-accent" : "hover:bg-accent",
        p.receded && "opacity-40",
      )}
    >
      {/* Call: the tree. Agent identity is the colour of the line that joins the call to its parent. */}
      <div className="relative flex h-full min-w-0 items-center gap-1.5 pr-2" style={{ paddingLeft: 8 + indent }}>
        {row.depth > 0 ? <Rails depth={row.depth} color={ink} /> : null}
        {canOpen ? (
          <button
            type="button"
            tabIndex={-1}
            aria-hidden
            onClick={(e) => {
              e.stopPropagation();
              p.onToggle();
            }}
            className="relative z-[1] -ml-1 grid size-5 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-press hover:text-foreground"
          >
            <ChevronRight className={cn("size-3.5 transition-transform duration-fill ease-lang motion-reduce:transition-none", open && "rotate-90")} aria-hidden />
          </button>
        ) : (
          <span className="w-4 shrink-0" aria-hidden />
        )}
        <span className={cn("relative z-[1] rounded-full", row.depth > 0 && (p.selected ? "bg-press" : "bg-card"))}>
          <StatusMark status={status} still={still} />
        </span>
        {/* The agent node's face, in the same hue as the rail that joins the call to its parent. */}
        <NodeAvatar id={agent} size="xs" title={agent} className="relative z-[1]" />
        {!isGroup && callVersion(row.node.step) ? (
          <span className="af-figure shrink-0 text-meta text-muted-foreground" title="Agent node version">
            {callVersion(row.node.step)}
          </span>
        ) : null}
        {isGroup ? (
          <GroupName group={row.group} />
        ) : (
          <>
            <span
              className={cn(
                "min-w-0 truncate font-medium",
                row.node.status === "cancelled" && "text-muted-foreground line-through",
                p.matched && "rounded-sm bg-gold/25 px-0.5",
              )}
              title={row.node.step.reasoner_id}
            >
              {row.node.step.reasoner_id}
            </span>
            {row.node.step.external ? (
              <span className="inline-flex shrink-0 items-center gap-1 text-meta text-status-info" title={row.node.step.external.local_target ?? undefined}>
                <Network className="size-3" aria-hidden />
                {row.node.step.external.provider || "External"}
              </span>
            ) : null}
            {row.node.step.reuse?.hit ? <GitBranch className="size-3 shrink-0 text-muted-foreground" aria-label="Reused output" /> : null}
            {p.refused > 0 ? (
              <span className="inline-flex shrink-0 items-center gap-0.5 text-meta text-status-warning" title={`${p.refused} blocked by access`}>
                <ShieldAlert className="size-3" aria-hidden />
                <span className="af-figure">{p.refused}</span>
              </span>
            ) : null}
            {row.hasChildren && !row.open ? (
              <span className="ml-auto shrink-0 whitespace-nowrap pl-2 text-meta text-muted-foreground">
                <span className="af-figure">{row.node.descendants}</span> {row.node.descendants === 1 ? "call" : "calls"}
                {row.node.failedBelow > 0 ? (
                  <span className="text-status-error">
                    {" · "}
                    <span className="af-figure">{row.node.failedBelow}</span> failed
                  </span>
                ) : null}
              </span>
            ) : null}
          </>
        )}
      </div>

      {/* When, or how long */}
      <TimelineCell {...p} onPath={onPath} still={still} />

      {/* Took: a call's own time; a group's typical (median) time. */}
      <span
        className={cn(
          "af-figure whitespace-nowrap px-2 text-right text-meta",
          status === "timeout" ? "text-status-warning" : status === "failed" && !isGroup ? "text-status-error" : "text-muted-foreground",
        )}
      >
        {isGroup ? (
          <>
            <abbr title="Typical (median) time" className="no-underline">
              p50{" "}
            </abbr>
            {formatDuration(row.group.p50Ms)}
          </>
        ) : (
          formatDuration(row.node.endMs - row.node.startMs)
        )}
      </span>
    </div>
  );
});

function GroupName({ group }: { group: CallGroup }) {
  const bad = group.failed + group.timedOut;
  return (
    <span className="flex min-w-0 items-baseline gap-1.5">
      <span className="min-w-0 truncate font-medium" title={group.reasoner}>
        {group.reasoner}
      </span>
      <span className="af-figure shrink-0 text-meta text-muted-foreground">×{group.members.length}</span>
      {bad ? (
        <span className={cn("af-figure shrink-0 text-meta", group.failed ? "text-status-error" : "text-status-warning")}>
          {bad} {group.failed ? "failed" : "timed out"}
        </span>
      ) : null}
    </span>
  );
}

function TimelineCell(p: RowViewProps & { onPath: boolean; still: boolean }) {
  const { row, px } = p;
  const seg = (a: number, b: number) => {
    const l = px(a);
    const r = px(b);
    return { left: `${l * 100}%`, width: `max(2px, ${(r - l) * 100}%)` };
  };
  return (
    <div className="relative h-full overflow-hidden" aria-hidden>
      {p.ticks.map((t) => {
        const f = px(t);
        return f >= 0 && f <= 1 ? <span key={t} className="absolute inset-y-0 w-px bg-rule/60" style={{ left: `${f * 100}%` }} /> : null;
      })}
      {p.axis.segments
        .filter((s) => s.gap)
        .map((s) => (
          <span
            key={s.t0}
            className="absolute inset-y-0 bg-[repeating-linear-gradient(135deg,hsl(var(--rule)/0.7)_0_1px,transparent_1px_5px)]"
            style={seg(s.t0, s.t1)}
          />
        ))}
      {row.kind === "group" ? (
        <>
          <span
            className="absolute top-1/2 h-3 -translate-y-1/2 rounded-full border border-dashed border-faint"
            style={seg(row.group.startMs, row.group.endMs)}
          />
          {row.group.members.length <= GROUP_BARS
            ? row.group.members.map((m) => (
                <span
                  key={m.id}
                  className={cn("absolute top-1/2 h-2 -translate-y-1/2 rounded-full opacity-35", statusFillClass(m.status))}
                  style={seg(m.startMs, m.endMs)}
                />
              ))
            : null}
        </>
      ) : (
        <>
          {row.node.childCover.length ? (
            <span
              className={cn("absolute top-1/2 h-2 -translate-y-1/2 rounded-full opacity-35", statusFillClass(p.still ? "cancelled" : row.node.status))}
              style={seg(row.node.startMs, row.node.endMs)}
            />
          ) : null}
          {ownSegments(row.node).map(([a, b]) => (
            <span
              key={a}
              className={cn(
                "absolute top-1/2 h-2 -translate-y-1/2 rounded-full",
                statusFillClass(p.still ? "cancelled" : row.node.status),
                p.still && "opacity-50",
                !p.onPath && "opacity-25",
                p.critical && p.onPath && "ring-1 ring-foreground/60 ring-offset-1 ring-offset-card",
              )}
              style={seg(a, b)}
            />
          ))}
        </>
      )}
    </div>
  );
}

/** Two slanted strokes: the axis is broken here. */
function BreakGlyph() {
  return (
    <svg viewBox="0 0 8 10" className="h-2.5 w-2 shrink-0" aria-hidden>
      <path d="M1 9.5 4 0.5M4 9.5 7 0.5" stroke="currentColor" strokeWidth="1.2" fill="none" strokeLinecap="round" />
    </svg>
  );
}

/**
 * A folded idle stretch on the axis: the break glyph and how long nothing ran, said only as far as the break's
 * width allows ("20s idle", then "20s", then the glyph), so it never runs into the labels either side.
 */
function BreakLabel({ idleMs, f0, f1, plotPx }: { idleMs: number; f0: number; f1: number; plotPx: number }) {
  const room = (f1 - f0) * plotPx - 4;
  const d = formatOffset(idleMs);
  // About 6 px a character at the micro size, plus the glyph and padding.
  const fits = (text: string) => text.length * 6 + 18 <= room;
  const text = fits(`${d} idle`) ? `${d} idle` : fits(d) ? d : "";
  return (
    <span
      className="af-figure absolute top-1/2 z-[1] inline-flex -translate-x-1/2 -translate-y-1/2 items-center gap-1 whitespace-nowrap rounded-full bg-background px-1 text-micro text-muted-foreground"
      style={{ left: `${((f0 + f1) / 2) * 100}%` }}
      title={`${d} with nothing running, folded`}
    >
      <BreakGlyph />
      {text ? <span>{text}</span> : null}
    </span>
  );
}

/**
 * A call that never ran: the access layer refused it or holds it for tag approval. It hangs under the call that
 * made it, marked where the decision was made; selecting it selects that call.
 */
function RefusalRowView({
  id,
  row,
  grid,
  model,
  ticks,
  px,
  axis,
  focused,
  onClick,
  onToggle,
}: {
  id: string;
  onToggle: () => void;
  row: Extract<TraceRow, { kind: "refusal" }>;
  grid: string;
  model: TraceModel;
  ticks: number[];
  px: (t: number) => number;
  axis: TimeAxis;
  focused: boolean;
  onClick: () => void;
}) {
  const r: Refusal = row.refusal;
  const held = r.kind === "held";
  const Icon = held ? ShieldAlert : ShieldX;
  const ink = held ? "text-status-warning" : "text-status-error";
  const f = px(r.at);
  const many = row.members.length > 1;
  return (
    <div
      id={id}
      role="treeitem"
      aria-level={row.depth + 1}
      aria-selected={false}
      aria-expanded={many ? row.open : undefined}
      aria-label={rowLabel(row)}
      onClick={onClick}
      data-focused={focused || undefined}
      title={r.policy ? `${r.why} · ${r.policy}` : r.why}
      className={cn(grid, "h-full cursor-default select-none rounded-lg text-body hover:bg-accent")}
    >
      <div className="relative flex h-full min-w-0 items-center gap-1.5 pr-2" style={{ paddingLeft: 8 + row.depth * INDENT_PX }}>
        <Rails depth={row.depth} color={agentInk(model, r.target)} dashed />
        {many ? (
          <button
            type="button"
            tabIndex={-1}
            aria-hidden
            onClick={(e) => {
              e.stopPropagation();
              onToggle();
            }}
            className="relative z-[1] -ml-1 grid size-5 shrink-0 place-items-center rounded-md text-muted-foreground hover:bg-press hover:text-foreground"
          >
            <ChevronRight className={cn("size-3.5 transition-transform duration-fill ease-lang motion-reduce:transition-none", row.open && "rotate-90")} aria-hidden />
          </button>
        ) : (
          <span className="w-4 shrink-0" aria-hidden />
        )}
        <span className={cn("relative z-[1] grid size-4 shrink-0 place-items-center rounded-full bg-card", ink)}>
          <Icon className="size-3.5" aria-hidden />
        </span>
        <NodeAvatar id={r.target} size="xs" title={r.target} className="relative z-[1] opacity-70" />
        <span className="min-w-0 truncate text-muted-foreground" title={r.fn}>
          {r.fn}
        </span>
        {many ? <span className="af-figure shrink-0 text-meta font-medium text-foreground">×{row.members.length}</span> : null}
        {row.inGroup ? <span className="af-figure shrink-0 text-meta text-muted-foreground">+{formatOffset(r.at - model.startMs)}</span> : null}
      </div>
      <div className="relative h-full overflow-hidden" aria-hidden>
        {ticks.map((t) => {
          const x = px(t);
          return x >= 0 && x <= 1 ? <span key={t} className="absolute inset-y-0 w-px bg-rule/60" style={{ left: `${x * 100}%` }} /> : null;
        })}
        {axis.segments
          .filter((s) => s.gap)
          .map((s) => (
            <span
              key={s.t0}
              className="absolute inset-y-0 bg-[repeating-linear-gradient(135deg,hsl(var(--rule)/0.7)_0_1px,transparent_1px_5px)]"
              style={{ left: `${px(s.t0) * 100}%`, width: `${(px(s.t1) - px(s.t0)) * 100}%` }}
            />
          ))}
        {row.members.map((m) => {
          const x = m === r ? f : px(m.at);
          return x >= 0 && x <= 1 ? (
            <span
              key={m.id}
              className={cn("absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rotate-45 rounded-[2px]", held ? "bg-status-warning-fill" : "bg-status-error-fill")}
              style={{ left: `${x * 100}%` }}
            />
          ) : null;
        })}
      </div>
      <span className={cn("whitespace-nowrap px-2 text-right text-meta font-medium", ink)}>{held ? "Held" : "Refused"}</span>
    </div>
  );
}

/** The line diagram: each level keeps a quiet rule; this call's branch joins its parent in the agent's colour. */
function Rails({ depth, color, dashed = false }: { depth: number; color: string; dashed?: boolean }) {
  const x = (d: number) => 8 + d * INDENT_PX - 3;
  return (
    <span aria-hidden className="pointer-events-none absolute inset-0">
      {Array.from({ length: depth - 1 }, (_, i) => (
        <span key={i} className="absolute inset-y-0 w-px bg-rule" style={{ left: x(i + 1) }} />
      ))}
      {/* A call that never ran joins its caller faintly. */}
      <span className={cn("absolute inset-y-0 w-0.5 rounded-full", dashed && "opacity-40")} style={{ left: x(depth) - 0.5, background: color }} />
      <span className={cn("absolute top-1/2 h-0.5 rounded-full", dashed && "opacity-40")} style={{ left: x(depth), width: INDENT_PX - 6, background: color }} />
    </span>
  );
}

type Tip = { row: CallOrGroupRow; x: number; w: number; y: number };
const TIP_PX = 208;

function TraceTip({ tip, model }: { tip: Tip; model: TraceModel }) {
  const { row } = tip;
  const lines: [string, string][] = [];
  let title: string;
  if (row.kind === "group") {
    const g = row.group;
    title = `${g.reasoner} ×${g.members.length}`;
    lines.push(["Agent node", g.agent]);
    lines.push(["Typical", formatDuration(g.p50Ms)]);
    lines.push(["p95", formatDuration(g.p95Ms)]);
    lines.push(["Slowest", formatDuration(g.maxMs)]);
    if (g.failed) lines.push(["Failed", String(g.failed)]);
    if (g.timedOut) lines.push(["Timed out", String(g.timedOut)]);
    if (g.inside) lines.push(["Calls inside", String(g.inside)]);
  } else {
    const n = row.node;
    title = n.step.reasoner_id;
    lines.push(["Agent node", n.step.agent_node_id]);
    lines.push(["Started", `+${formatOffset(n.startMs - model.startMs)}`]);
    lines.push(["Took", formatDuration(n.endMs - n.startMs)]);
    if (n.children.length) {
      lines.push(["Own time", formatDuration(n.selfMs)]);
      lines.push(["Calls inside", String(n.descendants)]);
    }
  }
  return (
    <div
      role="presentation"
      className="pointer-events-none absolute z-20 min-w-[11rem] rounded-lg bg-popover px-2.5 py-2 text-meta text-popover-foreground shadow-md ring-1 ring-border"
      // Beside the pointer, flipped to its left near the right edge so it never runs off the plot.
      style={{ left: tip.x + 12 + TIP_PX > tip.w ? Math.max(8, tip.x - 12 - TIP_PX) : tip.x + 12, top: tip.y, maxWidth: TIP_PX }}
    >
      <p className="m-0 mb-1 font-medium text-foreground">{title}</p>
      <dl className="m-0 grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5">
        {lines.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-muted-foreground">{k}</dt>
            <dd className="af-figure m-0 text-right">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
