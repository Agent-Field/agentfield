import type { DevDashboard, DevWindow } from "@/services/dashboardService";
import { utcMoment } from "@/components/kit/timeLabels";

export { bucketLabel, utcDay, utcMoment } from "@/components/kit/timeLabels";
export { FAILING, RISING_MIN, groupTrend, runsLink, type GroupTrend } from "@/components/kit/failureGroups";

/*
 * The Developer dashboard's reading of its data: which window is on screen, what counts as a new or rising failure
 * group, and the words for a stopped reasoner. Pure functions, so the rules are tested without rendering.
 */

export const WINDOWS: { value: DevWindow; label: string; words: string }[] = [
  { value: "24h", label: "24 h", words: "last 24 h" },
  { value: "7d", label: "7 d", words: "last 7 days" },
  { value: "30d", label: "30 d", words: "last 30 days" },
];

export function windowWords(w: DevWindow): string {
  return WINDOWS.find((x) => x.value === w)?.words ?? w;
}

export function isDevWindow(v: string | null): v is DevWindow {
  return v === "24h" || v === "7d" || v === "30d";
}

/** "21 h", "3 d", "40 min": how long, in the largest whole unit. */
export function ago(seconds: number): string {
  if (seconds < 3_600) return `${Math.max(1, Math.round(seconds / 60))} min`;
  if (seconds < 2 * 86_400) return `${Math.round(seconds / 3_600)} h`;
  return `${Math.round(seconds / 86_400)} d`;
}

/** "about 78 an hour", or a day rate below one an hour. */
export function usualRate(perHour: number): string {
  if (perHour >= 1.5) return `about ${Math.round(perHour).toLocaleString()} an hour`;
  return `about ${Math.round(perHour * 24).toLocaleString()} a day`;
}

/** The whole sentence for a stopped reasoner, for the hover and screen readers. */
export function stallSentence(s: DevDashboard["stalls"][number]): string {
  return `${s.agent}.${s.reasoner} has started no runs since ${utcMoment(s.last_run_at)}. It usually starts ${usualRate(s.usual_per_hour)}.`;
}

/** Failed share of runs as text: two significant places under 1%, so 0.14% and 4.0% both read. */
export function failRate(failed: number, runs: number): string {
  if (!runs || !failed) return "0%";
  const p = (failed / runs) * 100;
  if (p < 0.01) return "<0.01%";
  if (p < 1) return `${p.toFixed(2)}%`;
  if (p < 10) return `${p.toFixed(1)}%`;
  return `${Math.round(p)}%`;
}
