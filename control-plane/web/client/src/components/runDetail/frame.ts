import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Coalesces a pointer-driven update to one call per animation frame. Pointer events can fire several times a
 * frame; each one setting React state re-renders the whole trace, so only the last value of each frame is kept.
 */
export function useFrameCoalesced<T>(fn: (value: T) => void): (value: T) => void {
  const raf = useRef(0);
  const last = useRef<T>(undefined as T);
  const latest = useRef(fn);
  latest.current = fn;
  useEffect(() => () => cancelAnimationFrame(raf.current), []);
  return useCallback((value: T) => {
    last.current = value;
    if (raf.current) return;
    raf.current = requestAnimationFrame(() => {
      raf.current = 0;
      latest.current(last.current);
    });
  }, []);
}

/** True only once `on` has held for `ms`, so a fast load never flashes a placeholder. */
export function useAfter(on: boolean, ms = 300): boolean {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    if (!on) {
      setShown(false);
      return;
    }
    const t = setTimeout(() => setShown(true), ms);
    return () => clearTimeout(t);
  }, [on, ms]);
  return on && shown;
}
