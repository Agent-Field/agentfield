/**
 * The Runs log query: what the URL holds, how the query bar's key:value
 * tokens read, and which time window a query covers. Pure, so the page and
 * its tests share one definition.
 */

export type RangeKey = "15m" | "1h" | "24h" | "7d" | "30d" | "custom";
export type SortKey = "newest" | "oldest" | "longest" | "shortest";
export type FacetKey = "status" | "agent" | "reasoner";

export const FACET_KEYS: FacetKey[] = ["status", "agent", "reasoner"];

export const RANGE_SPANS: Record<Exclude<RangeKey, "custom">, number> = {
  "15m": 15 * 60_000,
  "1h": 60 * 60_000,
  "24h": 24 * 60 * 60_000,
  "7d": 7 * 24 * 60 * 60_000,
  "30d": 30 * 24 * 60 * 60_000,
};

export const RANGE_LABELS: Record<RangeKey, string> = {
  "15m": "last 15 m",
  "1h": "last 1 h",
  "24h": "last 24 h",
  "7d": "last 7 d",
  "30d": "last 30 d",
  custom: "custom range",
};

export interface RunLogQuery {
  range: RangeKey;
  /** ISO bounds, set only for a custom range. */
  from?: string;
  to?: string;
  status: string[];
  agent: string[];
  reasoner: string[];
  /** Free text: a run id, a step id, or words in a name or error. */
  text: string;
  minMs?: number;
  maxMs?: number;
  sort: SortKey;
  /** A failure group (cause id from /run-log/failures): only its runs. */
  cause?: string;
  /** The run list is open without a filter ("All runs"). */
  list?: boolean;
  /** The run open in the side panel. */
  run?: string;
  /** Draw the period just before beside this one. */
  compare?: boolean;
  /** Agent versions ("2.0.0" or "node@2.0.0"), from a traffic split. */
  version?: string[];
  /** Routes ("invoice.process" or "invoice.process:b"). */
  route?: string[];
}

export const DEFAULT_QUERY: RunLogQuery = {
  range: "24h",
  status: [],
  agent: [],
  reasoner: [],
  text: "",
  sort: "newest",
};

const SORTS: SortKey[] = ["newest", "oldest", "longest", "shortest"];
const RANGES: RangeKey[] = ["15m", "1h", "24h", "7d", "30d", "custom"];

function list(params: URLSearchParams, key: string): string[] {
  return params
    .getAll(key)
    .flatMap((v) => v.split(","))
    .map((v) => v.trim())
    .filter(Boolean);
}

function validIso(v: string | null): string | undefined {
  if (!v) return undefined;
  const t = Date.parse(v);
  return Number.isNaN(t) ? undefined : new Date(t).toISOString();
}

function wholeMs(v: string | null): number | undefined {
  if (v == null || v === "") return undefined;
  const n = Number(v);
  return Number.isInteger(n) && n >= 0 ? n : undefined;
}

export function parseQuery(params: URLSearchParams): RunLogQuery {
  const q: RunLogQuery = {
    ...DEFAULT_QUERY,
    status: list(params, "status").map((s) => s.toLowerCase()),
    agent: list(params, "agent"),
    reasoner: list(params, "reasoner"),
    text: (params.get("q") ?? params.get("search") ?? "").trim(),
  };
  const range = params.get("range") as RangeKey | null;
  if (range && RANGES.includes(range)) q.range = range;
  if (q.range === "custom") {
    const from = validIso(params.get("from"));
    const to = validIso(params.get("to"));
    if (from && to && from < to) {
      q.from = from;
      q.to = to;
    } else {
      q.range = DEFAULT_QUERY.range;
    }
  }
  const sort = params.get("sort") as SortKey | null;
  if (sort && SORTS.includes(sort)) q.sort = sort;
  const minMs = wholeMs(params.get("min_ms"));
  const maxMs = wholeMs(params.get("max_ms"));
  if (minMs !== undefined) q.minMs = minMs;
  if (maxMs !== undefined) q.maxMs = maxMs;
  const cause = params.get("cause");
  if (cause && /^[0-9a-f]{16}$/.test(cause)) q.cause = cause;
  if (params.get("list") === "1") q.list = true;
  const run = params.get("run");
  if (run) q.run = run;
  if (params.get("compare") === "1") q.compare = true;
  const version = list(params, "version");
  if (version.length) q.version = version;
  const route = list(params, "route");
  if (route.length) q.route = route;
  return q;
}

export function toSearchParams(q: RunLogQuery): URLSearchParams {
  const p = new URLSearchParams();
  if (q.range !== DEFAULT_QUERY.range) p.set("range", q.range);
  if (q.range === "custom" && q.from && q.to) {
    p.set("from", q.from);
    p.set("to", q.to);
  }
  for (const key of FACET_KEYS) {
    if (q[key].length) p.set(key, q[key].join(","));
  }
  if (q.text) p.set("q", q.text);
  if (q.minMs !== undefined) p.set("min_ms", String(q.minMs));
  if (q.maxMs !== undefined) p.set("max_ms", String(q.maxMs));
  if (q.sort !== DEFAULT_QUERY.sort) p.set("sort", q.sort);
  if (q.cause) p.set("cause", q.cause);
  if (q.list) p.set("list", "1");
  if (q.run) p.set("run", q.run);
  if (q.compare) p.set("compare", "1");
  if (q.version?.length) p.set("version", q.version.join(","));
  if (q.route?.length) p.set("route", q.route.join(","));
  return p;
}

const UNIT_MS: Record<string, number> = { ms: 1, s: 1000, m: 60_000, h: 3_600_000 };

function durationMs(v: string): number | null {
  const m = /^(\d+(?:\.\d+)?)(ms|s|m|h)$/.exec(v.trim().toLowerCase());
  if (!m) return null;
  return Math.round(Number(m[1]) * UNIT_MS[m[2]]);
}

/** Reads `>30s`, `<2m` or `10s..1m`. */
export function parseDurationToken(v: string): { minMs?: number; maxMs?: number } | null {
  const range = v.split("..");
  if (range.length === 2) {
    const lo = durationMs(range[0]);
    const hi = durationMs(range[1]);
    return lo !== null && hi !== null ? { minMs: lo, maxMs: hi } : null;
  }
  const op = v[0];
  const n = durationMs(v.slice(1));
  if (n === null) return null;
  if (op === ">") return { minMs: n };
  if (op === "<") return { maxMs: n };
  return null;
}

export type FacetValues = Partial<Record<FacetKey, string[]>>;

export interface ParsedTokens {
  status: string[];
  agent: string[];
  reasoner: string[];
  text: string;
  minMs?: number;
  maxMs?: number;
}

function expand(value: string, known: string[] | undefined): string[] {
  if (!value.includes("*")) return [value];
  const pattern = new RegExp(
    "^" + value.split("*").map((s) => s.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*") + "$",
    "i",
  );
  return (known ?? []).filter((k) => pattern.test(k));
}

/**
 * Splits query bar text into facet values, a duration bound and the free
 * text left over. A wildcard expands to the real values it matches.
 */
export function parseTokens(input: string, facets: FacetValues): ParsedTokens {
  const out: ParsedTokens = { status: [], agent: [], reasoner: [], text: "" };
  const words: string[] = [];
  for (const word of input.trim().split(/\s+/).filter(Boolean)) {
    const i = word.indexOf(":");
    const key = i > 0 ? word.slice(0, i).toLowerCase() : "";
    const value = i > 0 ? word.slice(i + 1) : "";
    if (value && (FACET_KEYS as string[]).includes(key)) {
      const k = key as FacetKey;
      for (const v of value.split(",").filter(Boolean)) {
        for (const e of expand(k === "status" ? v.toLowerCase() : v, facets[k])) {
          if (!out[k].includes(e)) out[k].push(e);
        }
      }
      continue;
    }
    if (key === "duration" && value) {
      const d = parseDurationToken(value);
      if (d) {
        Object.assign(out, d);
        continue;
      }
    }
    words.push(word);
  }
  out.text = words.join(" ");
  return out;
}

export interface TimeWindow {
  from: Date;
  to: Date;
}

/**
 * The window a query covers. A relative range ends at the next whole minute,
 * so its bars line up with the minute rollup and its counts are exact.
 */
export function windowFor(q: RunLogQuery, now: Date): TimeWindow {
  if (q.range === "custom" && q.from && q.to) {
    return { from: new Date(q.from), to: new Date(q.to) };
  }
  const span = RANGE_SPANS[q.range === "custom" ? "24h" : q.range];
  const to = Math.ceil((now.getTime() + 1) / 60_000) * 60_000;
  return { from: new Date(to - span), to: new Date(to) };
}

/** Moves the window by its own span; never past now. */
export function shiftWindow(q: RunLogQuery, direction: -1 | 1, now: Date): RunLogQuery {
  const w = windowFor(q, now);
  const span = w.to.getTime() - w.from.getTime();
  const limit = windowFor({ ...q, range: "1h" }, now).to.getTime();
  let to = w.to.getTime() + direction * span;
  if (to > limit) to = limit;
  return {
    ...q,
    range: "custom",
    from: new Date(to - span).toISOString(),
    to: new Date(to).toISOString(),
  };
}

export function isFiltered(q: RunLogQuery): boolean {
  return (
    FACET_KEYS.some((k) => q[k].length > 0) ||
    !!q.cause ||
    q.text !== "" ||
    q.minMs !== undefined ||
    q.maxMs !== undefined ||
    !!q.version?.length ||
    !!q.route?.length
  );
}

/** One chip per active filter, in query-bar order, with how to remove it. */
export interface QueryChip {
  id: string;
  label: string;
  remove: (q: RunLogQuery) => RunLogQuery;
}

/** A duration in the run log query syntax (`duration:>1.5s`), which the parser reads back. Not for display: see utils/duration. */
export function formatQueryDuration(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  if (ms < 60_000) return `${+(ms / 1000).toFixed(1)}s`;
  if (ms < 3_600_000) return `${+(ms / 60_000).toFixed(1)}m`;
  return `${+(ms / 3_600_000).toFixed(1)}h`;
}

/** The run list shows: a filter, a cause or "All runs" opens it. */
export function listOpen(q: RunLogQuery): boolean {
  return isFiltered(q) || !!q.list;
}

/** Clears every filter, the cause and the list, keeping time and sort. */
export function clearFilters(q: RunLogQuery): RunLogQuery {
  return { ...q, status: [], agent: [], reasoner: [], text: "", minMs: undefined, maxMs: undefined, cause: undefined, list: undefined, run: undefined, version: undefined, route: undefined };
}

/** Chips that read as words, not a raw token: a derived status has no stored value a reader would know. */
const CHIP_LABELS: Record<string, string> = { "status:succeeded_with_blocks": "Succeeded with blocks" };

/** The statuses the Failing block groups (storage runLogFailingStatuses). */
const FAILING_STATUSES = ["failed", "timeout", "error"];

/**
 * Whether the query's status filter leaves out every failing status, so it can hold no failure groups. The Failing
 * block hides then: "Succeeded with blocks" alone must not list failures the runs below don't have.
 */
export function excludesFailures(q: RunLogQuery): boolean {
  return q.status.length > 0 && !q.status.some((s) => FAILING_STATUSES.includes(s));
}

export function chipsFor(q: RunLogQuery, causeLabel?: string): QueryChip[] {
  const chips: QueryChip[] = [];
  if (q.cause) {
    chips.push({ id: "cause", label: `cause:${causeLabel ?? q.cause}`, remove: (cur) => ({ ...cur, cause: undefined }) });
  }
  for (const k of FACET_KEYS) {
    for (const v of q[k]) {
      chips.push({
        id: `${k}:${v}`,
        label: CHIP_LABELS[`${k}:${v}`] ?? `${k}:${v}`,
        remove: (cur) => ({ ...cur, [k]: cur[k].filter((x) => x !== v) }),
      });
    }
  }
  if (q.minMs !== undefined && q.maxMs !== undefined) {
    chips.push({
      id: "duration",
      label: `duration:${formatQueryDuration(q.minMs)}..${formatQueryDuration(q.maxMs)}`,
      remove: (cur) => ({ ...cur, minMs: undefined, maxMs: undefined }),
    });
  } else if (q.minMs !== undefined) {
    chips.push({ id: "duration", label: `duration:>${formatQueryDuration(q.minMs)}`, remove: (cur) => ({ ...cur, minMs: undefined }) });
  } else if (q.maxMs !== undefined) {
    chips.push({ id: "duration", label: `duration:<${formatQueryDuration(q.maxMs)}`, remove: (cur) => ({ ...cur, maxMs: undefined }) });
  }
  for (const v of q.version ?? []) {
    chips.push({ id: `version:${v}`, label: `version:${v}`, remove: (cur) => ({ ...cur, version: cur.version?.filter((x) => x !== v) }) });
  }
  for (const v of q.route ?? []) {
    chips.push({ id: `route:${v}`, label: `route:${v}`, remove: (cur) => ({ ...cur, route: cur.route?.filter((x) => x !== v) }) });
  }
  if (q.text) {
    chips.push({ id: "text", label: `"${q.text}"`, remove: (cur) => ({ ...cur, text: "" }) });
  }
  return chips;
}

/** One time range in words: "Dec 4, 2:30 – 5:00 PM" on one day, otherwise both dates. */
export function formatTimeRange(a: Date, b: Date): string {
  const time: Intl.DateTimeFormatOptions = { hour: "numeric", minute: "2-digit" };
  const day = (d: Date) => d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  const t = (d: Date) => d.toLocaleTimeString(undefined, time);
  return a.toDateString() === b.toDateString()
    ? `${day(a)}, ${t(a)} – ${t(b)}`
    : `${day(a)}, ${t(a)} – ${day(b)}, ${t(b)}`;
}
