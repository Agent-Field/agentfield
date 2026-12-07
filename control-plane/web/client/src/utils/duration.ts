/**
 * The one way the control plane says how long something took: "265ms", "1.9s", "25s", "2m 5s", "3h", "1d 2h".
 * It rounds, so a computed average never shows a float, and drops a zero second part ("3h", not "3h 0m").
 * A missing value is "—". Run log query chips keep their own syntax (`duration:>1.5s`); that is input, not this.
 */
export function formatDuration(ms: number | null | undefined): string {
  if (ms == null || Number.isNaN(ms)) return "—";
  const v = Math.max(0, Math.round(ms));
  if (v < 1000) return `${v}ms`;
  if (v < 9_950) return `${(v / 1000).toFixed(1)}s`;
  // Round to the unit shown first, so 59.6 s reads "1m", never "60s".
  const secs = Math.round(v / 1000);
  if (secs < 60) return `${secs}s`;
  const pair = (big: number, bigUnit: string, small: number, smallUnit: string) =>
    small ? `${big}${bigUnit} ${small}${smallUnit}` : `${big}${bigUnit}`;
  if (secs < 3600) return pair(Math.floor(secs / 60), "m", secs % 60, "s");
  const mins = Math.round(v / 60_000);
  if (mins < 1440) return pair(Math.floor(mins / 60), "h", mins % 60, "m");
  const hours = Math.round(v / 3_600_000);
  return pair(Math.floor(hours / 24), "d", hours % 24, "h");
}
