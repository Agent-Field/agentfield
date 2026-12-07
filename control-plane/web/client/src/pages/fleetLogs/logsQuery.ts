import type { LogFilter } from "@/services/logsApi";

/*
 * The Logs page's state, all of it in the URL so a view can be shared:
 *   /logs?node=intake&level=error&text=refused&range=24h&view=lines&wrap=1&density=compact&live=1&line=123
 * The query bar reads and writes the same state as `key:value` tokens plus free text.
 */

export type LogRange = "15m" | "1h" | "24h" | "7d" | "30d" | "custom";
export type LogView = "lines" | "patterns";
export type Density = "comfortable" | "compact";

export const LIST_KEYS = ["node", "reasoner", "level", "version", "status"] as const;
export type ListKey = (typeof LIST_KEYS)[number];
export const ONE_KEYS = ["run", "execution", "pattern"] as const;
export type OneKey = (typeof ONE_KEYS)[number];
/** Every token the query bar understands, in the order it suggests them. */
export const TOKEN_KEYS = ["node", "reasoner", "level", "run", "execution", "version", "status", "pattern"] as const;
export type TokenKey = (typeof TOKEN_KEYS)[number];

export const RANGE_MS: Record<Exclude<LogRange, "custom">, number> = {
  "15m": 15 * 60_000,
  "1h": 3_600_000,
  "24h": 86_400_000,
  "7d": 7 * 86_400_000,
  "30d": 30 * 86_400_000,
};

export interface LogsQuery {
  node: string[];
  reasoner: string[];
  level: string[];
  version: string[];
  status: string[];
  run?: string;
  execution?: string;
  pattern?: string;
  text?: string;
  /** Unset means the default: the last 24 h, or the 24 h before the last line. */
  range?: LogRange;
  from?: string;
  to?: string;
  view: LogView;
  wrap: boolean;
  density: Density;
  live: boolean;
  /** The expanded line's event id. */
  line?: number;
}

export const EMPTY_QUERY: LogsQuery = {
  node: [],
  reasoner: [],
  level: [],
  version: [],
  status: [],
  view: "lines",
  wrap: false,
  density: "comfortable",
  live: false,
};

const RANGES = new Set<string>(["15m", "1h", "24h", "7d", "30d", "custom"]);

function list(p: URLSearchParams, key: string): string[] {
  return p
    .getAll(key)
    .flatMap((v) => v.split(","))
    .map((v) => v.trim())
    .filter(Boolean);
}

export function parseLogsQuery(p: URLSearchParams): LogsQuery {
  const q: LogsQuery = { ...EMPTY_QUERY, node: [], reasoner: [], level: [], version: [], status: [] };
  for (const k of LIST_KEYS) q[k] = Array.from(new Set(list(p, k)));
  for (const k of ONE_KEYS) {
    const v = p.get(k)?.trim();
    if (v) q[k] = v;
  }
  const text = p.get("text")?.trim();
  if (text) q.text = text;
  const range = p.get("range");
  if (range && RANGES.has(range)) q.range = range as LogRange;
  const from = p.get("from");
  const to = p.get("to");
  if (q.range === "custom" && from && to && !Number.isNaN(Date.parse(from)) && !Number.isNaN(Date.parse(to)) && Date.parse(from) < Date.parse(to)) {
    q.from = from;
    q.to = to;
  } else if (q.range === "custom") {
    q.range = undefined;
  }
  if (p.get("view") === "patterns") q.view = "patterns";
  q.wrap = p.get("wrap") === "1";
  q.density = p.get("density") === "compact" ? "compact" : "comfortable";
  q.live = p.get("live") === "1";
  const line = Number(p.get("line"));
  if (Number.isFinite(line) && line > 0) q.line = line;
  return q;
}

export function toLogsParams(q: LogsQuery): URLSearchParams {
  const p = new URLSearchParams();
  for (const k of LIST_KEYS) if (q[k].length) p.set(k, q[k].join(","));
  for (const k of ONE_KEYS) if (q[k]) p.set(k, q[k] as string);
  if (q.text) p.set("text", q.text);
  if (q.range) p.set("range", q.range);
  if (q.range === "custom" && q.from && q.to) {
    p.set("from", q.from);
    p.set("to", q.to);
  }
  if (q.view !== "lines") p.set("view", q.view);
  if (q.wrap) p.set("wrap", "1");
  if (q.density !== "comfortable") p.set("density", q.density);
  if (q.live) p.set("live", "1");
  if (q.line) p.set("line", String(q.line));
  return p;
}

/** A link to the Logs page with these filters. */
export function logsHref(q: Partial<LogsQuery>): string {
  const p = toLogsParams({ ...EMPTY_QUERY, ...q } as LogsQuery);
  const s = p.toString();
  return s ? `/logs?${s}` : "/logs";
}

export interface Window {
  from: Date;
  to: Date;
}

/** The window a query reads. A live window ends now. */
export function windowFor(q: LogsQuery, now: number): Window {
  if (q.range === "custom" && q.from && q.to) return { from: new Date(q.from), to: new Date(q.to) };
  const span = RANGE_MS[(q.range ?? "24h") as Exclude<LogRange, "custom">] ?? RANGE_MS["24h"];
  // Minute edges, so the rollup counts exactly and the query key stays stable within a minute.
  const to = Math.ceil(now / 60_000) * 60_000;
  return { from: new Date(to - span), to: new Date(to) };
}

/** The 24 h that end just after the fleet's newest line. */
export function windowEndingAt(latest: number, span = RANGE_MS["24h"]): { from: string; to: string } {
  const to = Math.ceil((latest + 60_000) / 60_000) * 60_000;
  return { from: new Date(to - span).toISOString(), to: new Date(to).toISOString() };
}

export function filterFor(q: LogsQuery, w: Window): LogFilter {
  return {
    from: w.from,
    to: w.to,
    node: q.node,
    reasoner: q.reasoner,
    level: q.level,
    version: q.version,
    status: q.status,
    run: q.run,
    execution: q.execution,
    text: q.text,
    pattern: q.pattern,
  };
}

export function isFiltered(q: LogsQuery): boolean {
  return LIST_KEYS.some((k) => q[k].length > 0) || ONE_KEYS.some((k) => !!q[k]) || !!q.text;
}

export function clearFilters(q: LogsQuery): LogsQuery {
  return { ...q, node: [], reasoner: [], level: [], version: [], status: [], run: undefined, execution: undefined, pattern: undefined, text: undefined, line: undefined };
}

/* ── Tokens ─────────────────────────────────────────────────────────── */

export interface Token {
  key: TokenKey | "text";
  value: string;
}

/** Splits input into tokens. `key:value` and `key:"quoted value"` are filters; the rest is text. */
export function parseTokens(input: string): Token[] {
  const out: Token[] = [];
  const words: string[] = [];
  const re = /(\w+):"([^"]*)"|(\w+):(\S+)|"([^"]*)"|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(input))) {
    const key = (m[1] ?? m[3])?.toLowerCase();
    const value = m[2] ?? m[4];
    if (key && (TOKEN_KEYS as readonly string[]).includes(key) && value) {
      out.push({ key: key as TokenKey, value: key === "level" ? value.toLowerCase() : value });
      continue;
    }
    words.push(m[5] ?? m[0]);
  }
  const text = words.join(" ").trim();
  if (text) out.push({ key: "text", value: text });
  return out;
}

/** Adds tokens to a query: list keys accumulate, single keys replace, text appends. */
export function applyTokens(q: LogsQuery, tokens: Token[]): LogsQuery {
  const next: LogsQuery = { ...q, line: undefined };
  for (const t of tokens) {
    if (t.key === "text") next.text = next.text ? `${next.text} ${t.value}` : t.value;
    else if ((LIST_KEYS as readonly string[]).includes(t.key)) {
      const k = t.key as ListKey;
      if (!next[k].includes(t.value)) next[k] = [...next[k], t.value];
    } else next[t.key as OneKey] = t.value;
  }
  return next;
}

export interface Chip {
  key: TokenKey | "text";
  value: string;
  label: string;
  remove: (q: LogsQuery) => LogsQuery;
}

/** The query as chips, in token order; each knows how to remove itself. */
export function chipsOf(q: LogsQuery): Chip[] {
  const out: Chip[] = [];
  for (const key of TOKEN_KEYS) {
    if ((LIST_KEYS as readonly string[]).includes(key)) {
      for (const v of q[key as ListKey])
        out.push({ key, value: v, label: `${key}:${v}`, remove: (x) => ({ ...x, line: undefined, [key]: x[key as ListKey].filter((y) => y !== v) }) });
    } else if (q[key as OneKey]) {
      const v = q[key as OneKey] as string;
      out.push({ key, value: v, label: `${key}:${v}`, remove: (x) => ({ ...x, line: undefined, [key]: undefined }) });
    }
  }
  if (q.text) out.push({ key: "text", value: q.text, label: `"${q.text}"`, remove: (x) => ({ ...x, line: undefined, text: undefined }) });
  return out;
}

/* ── Formatting ─────────────────────────────────────────────────────── */

const pad = (n: number, w = 2) => String(n).padStart(w, "0");

/** `HH:MM:SS.mmm` in local time; with the date when the window spans days. */
export function formatLineTime(ms: number, withDate: boolean): string {
  const d = new Date(ms);
  const t = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`;
  if (!withDate) return t;
  return `${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })} ${t}`;
}

/** "3m ago", "2h ago", "4d ago". */
export function formatAge(ms: number, now: number): string {
  const s = Math.max(0, Math.round((now - ms) / 1000));
  if (s < 60) return `${s}s ago`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m ago`;
  const h = Math.round(m / 60);
  if (h < 48) return `${h}h ago`;
  return `${Math.round(h / 24)}d ago`;
}

/** A line's attributes, one level deep, as key/value rows. Nested values stay JSON. */
export function flattenAttributes(raw: string | undefined): { key: string; value: string }[] {
  if (!raw) return [];
  try {
    const v = JSON.parse(raw) as unknown;
    if (!v || typeof v !== "object" || Array.isArray(v)) return [{ key: "attributes", value: raw }];
    return Object.entries(v as Record<string, unknown>).map(([key, val]) => ({
      key,
      value: typeof val === "string" ? val : JSON.stringify(val),
    }));
  } catch {
    return [{ key: "attributes", value: raw }];
  }
}

/**
 * A link to the lines behind a failure group: the cause's longest unmasked fragment as text, over the span the
 * group was seen in. A run's error and the lines its calls logged are worded alike but rarely masked alike, so the
 * fragment finds them where an exact pattern would not.
 */
export function causeLogsHref(cause: string, firstSeen: string, lastSeen: string): string {
  const fragment =
    cause
      .split("…")
      .map((s) => s.replace(/^[\s'"`:,;=/\\(){}[\]<>|&?#@-]+|[\s'"`:,;=/\\(){}[\]<>|&?#@-]+$/g, ""))
      .sort((a, b) => b.length - a.length)[0]
      ?.slice(0, 80) ?? "";
  const from = Math.floor(Date.parse(firstSeen) / 60_000) * 60_000 - 60_000;
  const to = Math.ceil(Date.parse(lastSeen) / 60_000) * 60_000 + 60_000;
  return logsHref({
    text: fragment || undefined,
    level: ["error"],
    range: "custom",
    from: new Date(from).toISOString(),
    to: new Date(to).toISOString(),
  });
}
