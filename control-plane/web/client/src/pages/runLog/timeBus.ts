import { useSyncExternalStore } from "react";
import type { Domain } from "./timeNavigator";

/**
 * What moves at frame rate while a person drags or wheels the timeline: the
 * window being previewed and the instant a hovered row started. Views read it
 * through subscribe and paint with style, so a drag never re-renders the page
 * or the run list.
 */
export interface TimeBus {
  getPreview: () => Domain | null;
  setPreview: (d: Domain | null) => void;
  getMarker: () => number | null;
  setMarker: (t: number | null) => void;
  subscribe: (fn: () => void) => () => void;
}

export function createTimeBus(): TimeBus {
  let preview: Domain | null = null;
  let marker: number | null = null;
  const subs = new Set<() => void>();
  const emit = () => subs.forEach((fn) => fn());
  return {
    getPreview: () => preview,
    setPreview: (d) => {
      if (d === preview) return;
      preview = d;
      emit();
    },
    getMarker: () => marker,
    setMarker: (t) => {
      if (t === marker) return;
      marker = t;
      emit();
    },
    subscribe: (fn) => {
      subs.add(fn);
      return () => subs.delete(fn);
    },
  };
}

/** The previewed window, or null; re-renders only the component that asks. */
export function usePreview(bus: TimeBus): Domain | null {
  return useSyncExternalStore(bus.subscribe, bus.getPreview, bus.getPreview);
}
