/*
 * The one way the control plane names a moment and a chart bucket: UTC, short month and day.
 */

const UTC_TIME: Intl.DateTimeFormatOptions = { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", timeZone: "UTC" };

/** "Dec 4, 7:39 PM UTC": the one time format for a moment the page names. */
export function utcMoment(iso: string): string {
  return `${new Date(iso).toLocaleString("en-US", UTC_TIME)} UTC`;
}

export function utcDay(iso: string): string {
  return new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
}

/** The label of a bucket: an hour for 24 h, a day and hour for 7 d, a day for 30 d. */
export function bucketLabel(start: string, seconds: number): string {
  const d = new Date(start);
  if (seconds >= 86_400) return utcDay(start);
  const time = d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit", timeZone: "UTC" });
  return seconds >= 7_200 ? `${utcDay(start)}, ${time}` : time;
}
