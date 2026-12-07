import { memo } from "react";
import { EdgeLabelRenderer, getBezierPath, useStore, type EdgeProps } from "@xyflow/react";
import { OVERVIEW_ZOOM } from "./FlowCard";

/*
 * The graphs' edge: a port-to-port curve in neutral ink. Direction comes from the layout (calls flow left to
 * right, or top to bottom), so there is no arrowhead. Width is call volume; the error ink means a failure sits
 * at or below the target; a live call's edge runs a slow dash. Labels are plain figures on the card surface
 * and only show at reading zoom.
 */

export interface FlowEdgeData extends Record<string, unknown> {
  label?: string;
  width?: number;
  tone?: "bad" | "live";
  emphasis?: "muted" | "focus" | "default";
}

const readable = (s: { transform: [number, number, number] }) => s.transform[2] >= OVERVIEW_ZOOM;

export const FlowEdge = memo(({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data }: EdgeProps) => {
  const d = (data ?? {}) as FlowEdgeData;
  const showLabel = useStore(readable);
  const [path, lx, ly] = getBezierPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition, curvature: 0.35 });
  const stroke =
    d.tone === "bad" ? "hsl(var(--status-error))" : d.emphasis === "focus" ? "hsl(var(--foreground) / 0.55)" : d.tone === "live" ? "hsl(var(--status-info))" : "hsl(var(--muted-foreground) / 0.55)";
  const width = d.width ?? 1.5;
  const opacity = d.emphasis === "muted" ? 0.14 : d.tone === "bad" ? 0.85 : 1;
  return (
    <>
      <path
        id={id}
        d={path}
        fill="none"
        className={d.tone === "live" ? "af-flow-live" : undefined}
        style={{ stroke, strokeWidth: d.emphasis === "focus" ? Math.max(width, 2.25) : width, strokeLinecap: "round", opacity, transition: "opacity 150ms ease-out" }}
      />
      {d.label && showLabel && d.emphasis !== "muted" ? (
        <EdgeLabelRenderer>
          <div
            className="nodrag nopan pointer-events-none absolute rounded-full bg-card px-1.5 font-mono text-[11px] font-medium tabular-nums leading-[18px] text-muted-foreground shadow-[0_0_0_1px_hsl(var(--border))]"
            style={{ transform: `translate(-50%, -50%) translate(${lx}px, ${ly}px)`, color: d.tone === "bad" ? "hsl(var(--status-error))" : undefined }}
          >
            {d.label}
          </div>
        </EdgeLabelRenderer>
      ) : null}
    </>
  );
});
FlowEdge.displayName = "FlowEdge";
