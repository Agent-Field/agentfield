import { useCallback, useState } from "react";
import type { ReactNode } from "react";

/** Which secondary section is unfolded under the strip, if any. */
export type Panel = "failing" | "reasoners" | null;

export const PANEL_KEY = "agentfield.runs.panel";
/** The Reasoners fold's key before the strip; read once so an open choice carries over. */
const LEGACY_REASONERS_KEY = "agentfield.runs.reasonersOpen";

export function readPanel(): Panel {
  try {
    const v = localStorage.getItem(PANEL_KEY);
    if (v === "failing" || v === "reasoners") return v;
    if (v === null && localStorage.getItem(LEGACY_REASONERS_KEY) === "1") return "reasoners";
  } catch {
    /* storage blocked: start folded */
  }
  return null;
}

/**
 * The open panel, remembered across visits. Folded by default so the run list sits under the chart;
 * opening one section folds the other, so at most one list ever stands between the chart and the runs.
 */
export function usePanel(): [Panel, (p: Exclude<Panel, null>) => void] {
  const [panel, setPanel] = useState<Panel>(readPanel);
  const toggle = useCallback((p: Exclude<Panel, null>) => {
    setPanel((cur) => {
      const next = cur === p ? null : p;
      try {
        localStorage.setItem(PANEL_KEY, next ?? "none");
      } catch {
        /* stays per page view */
      }
      return next;
    });
  }, []);
  return [panel, toggle];
}

/**
 * One line between the chart and the runs: the folds for the secondary sections, and on the right a way
 * out of the cause filter. The unfolded section's body renders under it.
 */
export function SecondaryStrip({ folds, end, children }: { folds: ReactNode; end?: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex min-h-7 flex-wrap items-center gap-x-4 gap-y-1">
        {folds}
        {end ? <span className="ml-auto flex items-center">{end}</span> : null}
      </div>
      {children}
    </div>
  );
}
