import { ChevronRight } from "lucide-react";
import { cn } from "@/lib/utils";

/*
 * A payload read as fields instead of raw JSON: each key on its own line, its value typed by colour and shape (a
 * string as text, a number as a tabular figure, true/false as a chip, null faint), objects and lists as folds that
 * open in place. The first two levels start open, so a wrapper like {"input": {…}} never hides the fields. The JSON
 * itself stays one press away wherever this is used.
 */

const OPEN_DEPTH = 2;
/** Items a list shows before "+N more"; the JSON view has all of them. */
const LIST_LIMIT = 50;

type Json = null | boolean | number | string | Json[] | { [k: string]: Json };

function isBranch(v: unknown): v is Record<string, Json> | Json[] {
  return typeof v === "object" && v !== null;
}

function summary(v: Record<string, Json> | Json[]): string {
  if (Array.isArray(v)) return `${v.length.toLocaleString()} ${v.length === 1 ? "item" : "items"}`;
  const n = Object.keys(v).length;
  return `${n.toLocaleString()} ${n === 1 ? "field" : "fields"}`;
}

function Leaf({ value }: { value: Json }) {
  if (value === null) return <span className="font-mono text-faint">null</span>;
  if (typeof value === "boolean") {
    return <span className={cn("af-status-chip", "font-mono")} data-tone={value ? "ok" : "neutral"}>{String(value)}</span>;
  }
  if (typeof value === "number") return <span className="font-mono tabular-nums text-[hsl(var(--code-json-number))]">{value.toLocaleString()}</span>;
  const s = String(value);
  if (s === "") return <span className="text-faint">empty</span>;
  return <span className="whitespace-pre-wrap break-words text-foreground">{s}</span>;
}

function Field({ name, value, depth }: { name: string; value: Json; depth: number }) {
  if (!isBranch(value)) {
    return (
      <div className="grid grid-cols-[minmax(5rem,auto)_minmax(0,1fr)] items-baseline gap-x-3 py-0.5">
        <dt className="truncate font-mono text-meta text-[hsl(var(--code-json-key))]" title={name}>
          {name}
        </dt>
        <dd className="m-0 min-w-0 text-body">
          <Leaf value={value} />
        </dd>
      </div>
    );
  }
  const entries: [string, Json][] = Array.isArray(value) ? value.slice(0, LIST_LIMIT).map((v, i) => [String(i), v]) : Object.entries(value);
  const more = Array.isArray(value) ? value.length - entries.length : 0;
  return (
    <details open={depth < OPEN_DEPTH} className="group/df min-w-0">
      <summary className="flex h-6 cursor-default list-none items-center gap-1 [&::-webkit-details-marker]:hidden">
        <ChevronRight className="size-3 shrink-0 text-muted-foreground transition-transform duration-fill ease-lang group-open/df:rotate-90 motion-reduce:transition-none" aria-hidden />
        <span className="truncate font-mono text-meta text-[hsl(var(--code-json-key))]">{name}</span>
        <span className="text-meta text-muted-foreground">{summary(value)}</span>
      </summary>
      <dl className="m-0 ml-1.5 border-l border-rule pl-3">
        {entries.length ? entries.map(([k, v]) => <Field key={k} name={k} value={v} depth={depth + 1} />) : <dd className="m-0 text-meta text-faint">empty</dd>}
        {more > 0 ? <dd className="m-0 text-meta text-muted-foreground">+{more.toLocaleString()} more in JSON</dd> : null}
      </dl>
    </details>
  );
}

/** Fields for any JSON value. A bare value (a string, a number) shows as one leaf. */
export function DataFields({ data, className }: { data: unknown; className?: string }) {
  const value = data as Json;
  if (!isBranch(value)) {
    return (
      <div className={className}>
        <Leaf value={value} />
      </div>
    );
  }
  const entries: [string, Json][] = Array.isArray(value) ? value.slice(0, LIST_LIMIT).map((v, i) => [String(i), v]) : Object.entries(value);
  return (
    <dl className={cn("m-0 flex min-w-0 flex-col", className)}>
      {entries.map(([k, v]) => (
        <Field key={k} name={k} value={v} depth={0} />
      ))}
    </dl>
  );
}
