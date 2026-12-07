import { forwardRef, useId, useMemo, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { Pin, PinOff, Search, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { SUCCEEDED_WITH_BLOCKS } from "@/utils/status";
import {
  FACET_KEYS,
  chipsFor,
  parseTokens,
  type FacetKey,
  type RunLogQuery,
} from "./runLogQuery";

const nf = new Intl.NumberFormat();

export type FacetCounts = Partial<Record<FacetKey, { value: string; count: number }[]>>;

export interface PinnedQuery {
  label: string;
  search: string;
}

interface Suggestion {
  id: string;
  label: string;
  hint?: string;
  apply: () => void;
}

interface QueryBarProps {
  query: RunLogQuery;
  facets: FacetCounts;
  pins: PinnedQuery[];
  pinned: boolean;
  onChange: (q: RunLogQuery) => void;
  onTogglePin: () => void;
  onOpenPin: (p: PinnedQuery) => void;
  /** Controls at the bar's end (the facet menus). */
  trailing?: ReactNode;
  /** The selected cause's text, for its chip. */
  causeLabel?: string;
}

const KEY_HINTS: Record<string, string> = {
  status: "succeeded, failed, timeout…",
  agent: "the agent that ran it",
  reasoner: "the reasoner it called",
  duration: ">30s, <2m, 10s..1m",
};

export const QueryBar = forwardRef<HTMLInputElement, QueryBarProps>(function QueryBar(
  { query, facets, pins, pinned, onChange, onTogglePin, onOpenPin, trailing, causeLabel },
  inputRef,
) {
  const [draft, setDraft] = useState("");
  const [focused, setFocused] = useState(false);
  const [highlight, setHighlight] = useState(0);
  const listId = useId();
  const chips = chipsFor(query, causeLabel);

  const facetValues = useMemo(() => {
    const out: Partial<Record<FacetKey, string[]>> = {};
    for (const k of FACET_KEYS) out[k] = (facets[k] ?? []).map((v) => v.value);
    // A derived status the window's counts carry only once selected; typing it must still read as a status.
    if (!out.status?.includes(SUCCEEDED_WITH_BLOCKS)) out.status = [...(out.status ?? []), SUCCEEDED_WITH_BLOCKS];
    return out;
  }, [facets]);

  const commit = (text: string) => {
    const t = parseTokens(text, facetValues);
    const next: RunLogQuery = { ...query, run: undefined };
    for (const k of FACET_KEYS) next[k] = Array.from(new Set([...query[k], ...t[k]]));
    if (t.minMs !== undefined) next.minMs = t.minMs;
    if (t.maxMs !== undefined) next.maxMs = t.maxMs;
    if (t.text) next.text = query.text ? `${query.text} ${t.text}` : t.text;
    onChange(next);
    setDraft("");
    setHighlight(0);
  };

  const suggestions: Suggestion[] = useMemo(() => {
    const word = draft.split(/\s+/).pop() ?? "";
    const before = draft.slice(0, draft.length - word.length);
    const i = word.indexOf(":");
    if (i > 0) {
      const key = word.slice(0, i).toLowerCase() as FacetKey;
      const part = word.slice(i + 1).toLowerCase();
      if (!FACET_KEYS.includes(key)) return [];
      return (facets[key] ?? [])
        .filter((v) => v.value.toLowerCase().includes(part) && !query[key].includes(v.value))
        .slice(0, 8)
        .map((v) => ({
          id: `${key}:${v.value}`,
          label: `${key}:${v.value}`,
          hint: `${nf.format(v.count)} runs`,
          apply: () => commit(`${before}${key}:${v.value}`),
        }));
    }
    const keys = [...FACET_KEYS, "duration"]
      .filter((k) => !word || k.startsWith(word.toLowerCase()))
      .map((k) => ({
        id: `key:${k}`,
        label: `${k}:`,
        hint: KEY_HINTS[k],
        apply: () => {
          setDraft(`${before}${k}:${k === "duration" ? ">" : ""}`);
          setHighlight(0);
        },
      }));
    if (draft.trim()) return keys;
    const pinItems = pins.map((p) => ({ id: `pin:${p.search}`, label: p.label, hint: "Pinned", apply: () => onOpenPin(p) }));
    return [...pinItems, ...keys];
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, facets, pins, query]);

  const open = focused && suggestions.length > 0;
  const active = open ? suggestions[Math.min(highlight, suggestions.length - 1)] : undefined;

  const onKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown" && open) {
      e.preventDefault();
      setHighlight((h) => (h + 1) % suggestions.length);
    } else if (e.key === "ArrowUp" && open) {
      e.preventDefault();
      setHighlight((h) => (h - 1 + suggestions.length) % suggestions.length);
    } else if (e.key === "Tab" && open && draft) {
      e.preventDefault();
      active?.apply();
    } else if (e.key === "Enter") {
      e.preventDefault();
      // Enter takes a highlighted value; plain text is committed as typed.
      if (active && draft && draft.split(/\s+/).pop()!.includes(":")) active.apply();
      else if (draft.trim()) commit(draft);
      else if (active && active.id.startsWith("pin:")) active.apply();
    } else if (e.key === "Backspace" && !draft && chips.length) {
      onChange(chips[chips.length - 1].remove(query));
    } else if (e.key === "Escape") {
      e.stopPropagation();
      if (draft) setDraft("");
      else (e.target as HTMLInputElement).blur();
    }
  };

  return (
    <div className="relative">
      <div
        className={cn(
          "flex min-h-10 flex-wrap items-center gap-1.5 rounded-lg border bg-background px-2 py-1",
          focused && "border-foreground/30",
        )}
      >
        <Search className="mx-1 size-4 shrink-0 text-muted-foreground" aria-hidden />
        {chips.map((c) => (
          <span
            key={c.id}
            className="inline-flex h-7 max-w-[16rem] items-center gap-0.5 rounded-md bg-field pl-2 font-mono text-meta text-foreground"
          >
            <span className="truncate">{c.label}</span>
            <button
              type="button"
              className="relative flex size-7 items-center justify-center rounded-md text-muted-foreground after:absolute after:-inset-1.5 after:content-[''] [@media(hover:hover)]:hover:text-foreground"
              aria-label={`Remove ${c.label}`}
              onClick={() => onChange(c.remove(query))}
            >
              <X className="size-3.5" aria-hidden />
            </button>
          </span>
        ))}
        <input
          ref={inputRef}
          role="combobox"
          aria-expanded={open}
          aria-controls={listId}
          aria-activedescendant={active ? `${listId}-${active.id}` : undefined}
          aria-autocomplete="list"
          aria-label="Filter runs"
          value={draft}
          placeholder={chips.length ? "" : "Run ID, execution ID or error"}
          spellCheck={false}
          autoComplete="off"
          className="h-8 min-w-[12rem] flex-1 bg-transparent text-base outline-none placeholder:text-muted-foreground/80 sm:text-body"
          onChange={(e) => {
            setDraft(e.target.value);
            setHighlight(0);
          }}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={onKeyDown}
        />
        {trailing}
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="relative size-8 shrink-0 after:absolute after:-inset-1 after:content-['']"
              aria-label={pinned ? "Unpin this query" : "Pin this query"}
              aria-pressed={pinned}
              onClick={onTogglePin}
            >
              {pinned ? <PinOff className="size-4" aria-hidden /> : <Pin className="size-4" aria-hidden />}
            </Button>
          </TooltipTrigger>
          <TooltipContent className="text-meta">
            {pinned ? "Unpin this query" : "Pin this query to reach it from the filter box"}
          </TooltipContent>
        </Tooltip>
      </div>
      {open ? (
        <ul
          id={listId}
          role="listbox"
          aria-label="Suggestions"
          className="absolute left-0 top-full z-30 mt-1 max-h-72 w-full max-w-md origin-top overflow-y-auto overscroll-contain rounded-panel bg-popover p-1 text-body text-popover-foreground shadow-float"
        >
          {suggestions.map((s, i) => (
            <li
              key={s.id}
              id={`${listId}-${s.id}`}
              role="option"
              aria-selected={s === active}
              className={cn(
                "flex h-9 cursor-default items-center justify-between gap-3 rounded-sm px-2",
                s === active && "bg-accent text-accent-foreground",
              )}
              onPointerDown={(e) => e.preventDefault()}
              onPointerEnter={() => setHighlight(i)}
              onClick={() => s.apply()}
            >
              <span className={cn("truncate", !s.id.startsWith("pin:") && "font-mono text-meta")}>{s.label}</span>
              {s.hint ? <span className="shrink-0 text-meta tabular-nums text-muted-foreground">{s.hint}</span> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
});
