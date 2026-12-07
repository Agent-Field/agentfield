import { forwardRef, useId, useMemo, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { Check, ChevronDown, Search, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { StatusIcon } from "@/components/ui/status-pill";
import { NodeAvatar } from "@/components/kit/NodeAvatar";
import { cn } from "@/lib/utils";
import { getStatusLabel } from "@/utils/status";
import type { RunLogFacetValue } from "@/services/runLogApi";
import { applyTokens, chipsOf, parseTokens, TOKEN_KEYS, type ListKey, type LogsQuery, type TokenKey } from "./logsQuery";
import { LevelMark } from "./LogLevel";

const nf = new Intl.NumberFormat();

export type LogFacets = Partial<Record<"node" | "reasoner" | "level" | "version" | "status", RunLogFacetValue[]>>;

const HINTS: Record<TokenKey, string> = {
  node: "agent node",
  reasoner: "reasoner",
  level: "error, warn, info, debug",
  run: "run id",
  execution: "call id",
  version: "agent version",
  status: "run status",
  pattern: "masked message",
};

interface Suggestion {
  id: string;
  label: ReactNode;
  hint?: string;
  apply: () => void;
}

/**
 * Free text plus `key:value` tokens. A token becomes a chip; Backspace on an empty input removes the last one.
 * Typing `node:` suggests the window's nodes with their counts.
 */
export const LogQueryBar = forwardRef<HTMLInputElement, { query: LogsQuery; facets: LogFacets; onChange: (q: LogsQuery) => void }>(function LogQueryBar(
  { query, facets, onChange },
  inputRef,
) {
  const [draft, setDraft] = useState("");
  const [focused, setFocused] = useState(false);
  const [hi, setHi] = useState(0);
  const listId = useId();
  const chips = chipsOf(query);

  const commit = (text: string) => {
    if (!text.trim()) return;
    onChange(applyTokens(query, parseTokens(text)));
    setDraft("");
    setHi(0);
  };

  const suggestions: Suggestion[] = useMemo(() => {
    const word = draft.split(/\s+/).pop() ?? "";
    const before = draft.slice(0, draft.length - word.length);
    const [k, v] = word.includes(":") ? [word.slice(0, word.indexOf(":")).toLowerCase(), word.slice(word.indexOf(":") + 1).toLowerCase()] : [null, null];
    if (k && (TOKEN_KEYS as readonly string[]).includes(k)) {
      const values = facets[k as keyof LogFacets] ?? [];
      return values
        .filter((x) => x.value.toLowerCase().includes(v ?? ""))
        .slice(0, 8)
        .map((x) => ({
          id: `${k}:${x.value}`,
          label: (
            <span className="flex min-w-0 items-center gap-1.5">
              {k === "node" ? <NodeAvatar id={x.value} size="xs" /> : null}
              <span className="truncate">
                {k}:{x.value}
              </span>
            </span>
          ),
          hint: nf.format(x.count),
          apply: () => commit(`${before}${k}:${x.value.includes(" ") ? `"${x.value}"` : x.value}`),
        }));
    }
    if (!word) return [];
    return TOKEN_KEYS.filter((key) => key.startsWith(word.toLowerCase()) && key !== word.toLowerCase()).map((key) => ({
      id: key,
      label: `${key}:`,
      hint: HINTS[key],
      apply: () => setDraft(`${before}${key}:`),
    }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, facets, query]);

  const open = focused && suggestions.length > 0;
  const onKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>) => {
    if (open && (e.key === "ArrowDown" || e.key === "ArrowUp")) {
      e.preventDefault();
      setHi((h) => (h + (e.key === "ArrowDown" ? 1 : -1) + suggestions.length) % suggestions.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (open && suggestions[hi]) suggestions[hi].apply();
      else commit(draft);
    } else if (e.key === "Tab" && open && suggestions[hi]) {
      e.preventDefault();
      suggestions[hi].apply();
    } else if (e.key === "Backspace" && !draft && chips.length) {
      onChange(chips[chips.length - 1].remove(query));
    } else if (e.key === "Escape") {
      if (draft) setDraft("");
      else (e.target as HTMLInputElement).blur();
    }
  };

  return (
    <div className="relative">
      <div
        className="flex min-h-9 flex-wrap items-center gap-1 rounded-panel bg-field px-2 py-1"
        onClick={(e) => (e.currentTarget.querySelector("input") as HTMLInputElement | null)?.focus()}
      >
        <Search className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        {chips.map((c) => (
          <span key={`${c.key}:${c.value}`} className="inline-flex h-6 max-w-[22rem] items-center gap-1 rounded-md bg-press pl-1.5 pr-0.5 font-mono text-meta text-foreground">
            {c.key === "node" ? <NodeAvatar id={c.value} size="xs" /> : null}
            {c.key === "level" ? <LevelMark level={c.value} /> : null}
            <span className="truncate" title={c.label}>
              {c.label}
            </span>
            <button
              type="button"
              aria-label={`Remove ${c.label}`}
              onClick={(e) => {
                e.stopPropagation();
                onChange(c.remove(query));
              }}
              className="grid size-5 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"
            >
              <X className="size-3" aria-hidden />
            </button>
          </span>
        ))}
        <input
          ref={inputRef}
          value={draft}
          onChange={(e) => {
            setDraft(e.target.value);
            setHi(0);
          }}
          onFocus={() => setFocused(true)}
          onBlur={() => window.setTimeout(() => setFocused(false), 120)}
          onKeyDown={onKeyDown}
          placeholder={chips.length ? "" : "Search lines, or node:, level:, run:…"}
          aria-label="Search logs"
          aria-keyshortcuts="/"
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-autocomplete="list"
          className="h-7 min-w-[10rem] flex-1 bg-transparent font-mono text-body text-foreground outline-none placeholder:font-sans placeholder:text-muted-foreground"
        />
        {chips.length ? (
          <button
            type="button"
            className="af-btn"
            data-variant="quiet"
            data-size="sm"
            onClick={(e) => {
              e.stopPropagation();
              onChange({ ...query, node: [], reasoner: [], level: [], version: [], status: [], run: undefined, execution: undefined, pattern: undefined, text: undefined, line: undefined });
            }}
          >
            Clear
          </button>
        ) : null}
      </div>
      {open ? (
        <ul id={listId} role="listbox" className="absolute inset-x-0 top-full z-30 mt-1 max-h-72 overflow-auto rounded-panel bg-popover p-1 shadow-float">
          {suggestions.map((s, i) => (
            <li
              key={s.id}
              role="option"
              aria-selected={i === hi}
              onMouseDown={(e) => {
                e.preventDefault();
                s.apply();
              }}
              className={cn("flex h-8 cursor-default items-center justify-between gap-3 rounded-lg px-2 font-mono text-meta", i === hi && "bg-accent")}
            >
              {s.label}
              {s.hint ? <span className="shrink-0 font-sans tabular-nums text-muted-foreground">{s.hint}</span> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
});

/* ── Facet menus ─────────────────────────────────────────────────────── */

const FACETS: { key: ListKey; title: string; note?: string }[] = [
  { key: "node", title: "Agent node" },
  { key: "reasoner", title: "Reasoner" },
  { key: "level", title: "Level" },
  { key: "version", title: "Version" },
  { key: "status", title: "Run status", note: "Counts runs, not lines" },
];

const SHOWN = 10;

function FacetMenu({
  facet,
  values,
  query,
  loading,
  onChange,
}: {
  facet: (typeof FACETS)[number];
  values: RunLogFacetValue[];
  query: LogsQuery;
  loading: boolean;
  onChange: (q: LogsQuery) => void;
}) {
  const [all, setAll] = useState(false);
  const selected = query[facet.key];
  const merged = [...values];
  for (const s of selected) if (!merged.some((v) => v.value === s)) merged.push({ value: s, count: 0 });
  const shown = all ? merged : merged.slice(0, SHOWN);
  const set = (vals: string[]) => onChange({ ...query, line: undefined, [facet.key]: vals });
  const mark = (v: string) =>
    facet.key === "node" ? <NodeAvatar id={v} size="xs" /> : facet.key === "level" ? <LevelMark level={v} /> : facet.key === "status" ? <StatusIcon status={v} /> : null;
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className={cn("h-8 gap-1 px-2.5 text-body", selected.length > 0 && "bg-press")}>
          {facet.title}
          {selected.length > 0 ? <span className="tabular-nums text-muted-foreground">{selected.length}</span> : null}
          <ChevronDown className="size-3.5 text-muted-foreground" aria-hidden />
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-72 p-1">
        {facet.note ? <p className="px-2 pb-1 pt-1.5 text-meta text-muted-foreground">{facet.note}</p> : null}
        <div className="max-h-80 overflow-y-auto overscroll-contain">
          {!merged.length ? (
            <p className="px-2 py-1.5 text-meta text-muted-foreground">{loading ? "Counting…" : "None in range"}</p>
          ) : (
            <ul className="space-y-px" aria-label={facet.title}>
              {shown.map((v) => {
                const on = selected.includes(v.value);
                return (
                  <li key={v.value} className="group/facet relative">
                    <button
                      type="button"
                      aria-pressed={on}
                      onClick={() => set(on ? selected.filter((x) => x !== v.value) : [...selected, v.value])}
                      className={cn(
                        "flex h-8 w-full items-center gap-2 rounded-lg px-2 text-left text-body transition-[background-color] duration-fill ease-lang [@media(hover:hover)]:hover:bg-accent",
                        on && "bg-press",
                      )}
                    >
                      <span
                        aria-hidden
                        className={cn("flex size-3.5 shrink-0 items-center justify-center rounded border border-line-strong", on && "border-primary bg-primary text-primary-foreground")}
                      >
                        {on ? <Check className="size-3" strokeWidth={3} /> : null}
                      </span>
                      {mark(v.value)}
                      <span className="min-w-0 flex-1 truncate" title={v.value}>
                        {facet.key === "status" ? getStatusLabel(v.value) : v.value}
                      </span>
                      <span className="w-14 shrink-0 text-right text-meta tabular-nums text-muted-foreground">{nf.format(v.count)}</span>
                    </button>
                    {!on && merged.length > 1 ? (
                      <button
                        type="button"
                        onClick={() => set([v.value])}
                        className="absolute right-16 top-1/2 hidden h-6 -translate-y-1/2 rounded-md bg-accent px-1.5 text-meta text-muted-foreground focus-visible:block group-focus-within/facet:block [@media(hover:hover)]:group-hover/facet:block [@media(hover:hover)]:hover:text-foreground"
                      >
                        Only
                      </button>
                    ) : null}
                  </li>
                );
              })}
              {merged.length > SHOWN ? (
                <li>
                  <button type="button" className="h-8 px-2 text-meta text-muted-foreground [@media(hover:hover)]:hover:text-foreground" onClick={() => setAll((a) => !a)}>
                    {all ? "Fewer" : `${nf.format(merged.length - SHOWN)} more`}
                  </button>
                </li>
              ) : null}
            </ul>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

export function LogFacetMenus({ query, facets, loading, onChange }: { query: LogsQuery; facets: LogFacets; loading: boolean; onChange: (q: LogsQuery) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-0.5" role="group" aria-label="Filters">
      {FACETS.map((f) => (
        <FacetMenu key={f.key} facet={f} values={facets[f.key] ?? []} query={query} loading={loading} onChange={onChange} />
      ))}
    </div>
  );
}
