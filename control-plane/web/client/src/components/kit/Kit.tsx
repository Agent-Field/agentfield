import { Fragment, type ComponentProps, type ReactNode } from "react";
import { Link } from "react-router";
import { ChevronRight, CircleAlert, Info, type LucideIcon } from "lucide-react";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

/*
 * The control plane's kit, in the WorkAF language. Each part is a thin wrapper over a src/styles/kit.css rule, so a
 * view composes these and never sets its own colour, size or radius.
 */

// ── Page header ──────────────────────────────────────────────────────────────────────────────────────

/** A large title, a quiet meta line under it (chip · time · duration), and the page's actions at the right. */
export function PageHeader({
  title,
  meta,
  actions,
  aside,
  children,
  className,
}: {
  title: ReactNode;
  /** Items of the meta line; separated by a middle dot. Falsy items are dropped. */
  meta?: ReactNode[];
  actions?: ReactNode;
  /** A short right-aligned fact under the actions (a spend meter, an end state). */
  aside?: ReactNode;
  children?: ReactNode;
  className?: string;
}) {
  const items = (meta ?? []).filter(Boolean);
  return (
    <header className={cn("flex flex-col gap-3 pb-2 pt-4", className)}>
      <div className="flex min-w-0 items-start justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <h1 className="af-title">{title}</h1>
          {items.length ? (
            <p className="af-meta">
              {items.map((m, i) => (
                <Fragment key={i}>
                  {i > 0 ? (
                    <span className="af-sep" aria-hidden>
                      ·
                    </span>
                  ) : null}
                  {m}
                </Fragment>
              ))}
            </p>
          ) : null}
        </div>
        {actions || aside ? (
          <div className="flex shrink-0 flex-col items-end gap-2">
            {actions ? <div className="flex items-center gap-1">{actions}</div> : null}
            {aside ? <div className="af-meta">{aside}</div> : null}
          </div>
        ) : null}
      </div>
      {children}
    </header>
  );
}

// ── Section ──────────────────────────────────────────────────────────────────────────────────────────

/** A heading and its content, never boxed. `to` adds a quiet "All ›" link at the heading's end. */
export function Section({
  title,
  count,
  to,
  toLabel = "All",
  actions,
  children,
  className,
  id,
}: {
  title: ReactNode;
  count?: ReactNode;
  to?: string;
  toLabel?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  id?: string;
}) {
  const headingId = id ? `${id}-title` : undefined;
  return (
    <section className={cn("af-panel flex min-w-0 flex-col gap-2", className)} aria-labelledby={headingId}>
      <div className="flex min-h-8 items-center justify-between gap-3 px-2">
        <h2 id={headingId} className="af-section-title flex items-baseline gap-2">
          {title}
          {count !== undefined ? <span className="af-figure text-meta font-normal text-muted-foreground">{count}</span> : null}
        </h2>
        <div className="flex items-center gap-1">
          {actions}
          {to ? (
            <Link to={to} className="af-btn" data-size="sm">
              {toLabel}
              <ChevronRight aria-hidden />
            </Link>
          ) : null}
        </div>
      </div>
      {children}
    </section>
  );
}

// ── Chip ─────────────────────────────────────────────────────────────────────────────────────────────

/** A rounded grey reference: a repo, an agent node, a run id. A `to` makes it a link. */
export function Chip({ icon: Icon, children, to, title, className }: { icon?: LucideIcon; children: ReactNode; to?: string; title?: string; className?: string }) {
  const body = (
    <>
      {Icon ? <Icon aria-hidden /> : null}
      <span className="truncate">{children}</span>
    </>
  );
  return to ? (
    <Link to={to} className={cn("af-chip", className)} title={title}>
      {body}
    </Link>
  ) : (
    <span className={cn("af-chip", className)} title={title}>
      {body}
    </span>
  );
}

// ── Row ──────────────────────────────────────────────────────────────────────────────────────────────

type RowBase = {
  lead?: ReactNode;
  title: ReactNode;
  sub?: ReactNode;
  /** Right-aligned tabular meta: "$0.05 · 3m". */
  end?: ReactNode;
  chevron?: boolean;
  selected?: boolean;
  className?: string;
};

/** One line: a mark, a title with an optional quiet second clause, meta at the right, a chevron. */
export function Row({ to, onClick, ...p }: RowBase & { to?: string; onClick?: () => void } & Omit<ComponentProps<"div">, "title" | "onClick">) {
  const { lead, title, sub, end, chevron = Boolean(to || onClick), selected, className, ...rest } = p;
  const body = (
    <>
      <span className="flex w-4 justify-center">{lead}</span>
      <span className="af-row-title">
        <span>{title}</span>
        {sub ? <span className="af-row-sub"> {sub}</span> : null}
      </span>
      <span className="af-row-end">{end}</span>
      {chevron ? <ChevronRight className="af-row-chevron" aria-hidden /> : <span />}
    </>
  );
  if (to) {
    return (
      <Link to={to} className={cn("af-row", className)} aria-current={selected || undefined}>
        {body}
      </Link>
    );
  }
  if (onClick) {
    return (
      <button type="button" onClick={onClick} className={cn("af-row w-full text-left", className)} aria-pressed={selected}>
        {body}
      </button>
    );
  }
  return (
    <div {...rest} className={cn("af-row", className)}>
      {body}
    </div>
  );
}

// ── Ask card ─────────────────────────────────────────────────────────────────────────────────────────

/** Something waits on you: a gold "Your call", the question, its context, actions on a hairline foot. */
export function AskCard({
  kicker = "Your call",
  title,
  meta,
  children,
  actions,
  when,
  tone = "gold",
}: {
  tone?: "gold" | "error" | "warning";
  kicker?: string;
  title: ReactNode;
  meta?: ReactNode;
  children?: ReactNode;
  actions?: ReactNode;
  when?: ReactNode;
}) {
  return (
    <section className="af-ask" data-tone={tone} aria-label={typeof title === "string" ? title : kicker}>
      <div className="af-ask-body">
        <div className="flex items-center justify-between gap-3">
          <span className="af-ask-kicker">{kicker}</span>
          {when ? <span className="af-figure text-meta text-muted-foreground">{when}</span> : null}
        </div>
        <h3 className="af-ask-title">{title}</h3>
        {meta ? <p className="m-0 mt-1 text-body text-muted-foreground">{meta}</p> : null}
        {children ? <div className="mt-3 text-body text-foreground">{children}</div> : null}
      </div>
      {actions ? <div className="af-ask-foot">{actions}</div> : null}
    </section>
  );
}

// ── Facts (the rail's Details) ───────────────────────────────────────────────────────────────────────

export function Facts({ items }: { items: { label: ReactNode; value: ReactNode }[] }) {
  return (
    <dl className="af-facts">
      {items
        .filter((i) => i.value !== null && i.value !== undefined && i.value !== "")
        .map((i, n) => (
          <Fragment key={n}>
            <dt>{i.label}</dt>
            <dd>{i.value}</dd>
          </Fragment>
        ))}
    </dl>
  );
}

// ── States ───────────────────────────────────────────────────────────────────────────────────────────

/** Nothing here yet: what this place holds, and the one way to start. */
export function EmptyState({ title, children, action }: { title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-start gap-2 px-2 py-6">
      <p className="af-section-title">{title}</p>
      {children ? <p className="m-0 max-w-prose text-body text-muted-foreground">{children}</p> : null}
      {action ? <div className="mt-1">{action}</div> : null}
    </div>
  );
}

/** A read failed: what did not load, the reason, and a way to try again. */
export function ErrorState({ title, reason, onRetry }: { title: ReactNode; reason?: ReactNode; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-panel bg-status-error/[0.07] px-4 py-3">
      <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0 text-status-error" />
      <div className="min-w-0 flex-1">
        <p className="m-0 text-body font-medium text-foreground">{title}</p>
        {reason ? <p className="m-0 mt-0.5 text-body text-muted-foreground">{reason}</p> : null}
      </div>
      {onRetry ? (
        <button type="button" className="af-btn" data-variant="quiet" data-size="sm" onClick={onRetry}>
          Try again
        </button>
      ) : null}
    </div>
  );
}

/** One skeleton shape. Pages draw their own layout and put these where values will land. */
export function Skel({ className }: { className?: string }) {
  return <span aria-hidden className={cn("af-skel block", className)} />;
}

/** Loading rows that keep the page's own row height. */
export function SkelRows({ count = 5, label }: { count?: number; label: string }) {
  return (
    <div aria-busy="true" className="flex flex-col gap-0.5">
      <span role="status" className="sr-only">
        {label}
      </span>
      {Array.from({ length: count }, (_, i) => (
        <div key={i} className="flex h-row items-center gap-3 px-2">
          <Skel className="size-3.5 rounded-full" />
          <Skel className="h-3 flex-1" />
          <Skel className="h-3 w-16" />
        </div>
      ))}
    </div>
  );
}

// ── Icon count (a glyph and a number in place of "4 reasoners") ─────────────────────────────────────

/** A count carried by a glyph: "⌬ 4". The noun is the hover and the screen-reader text, so a row stays short. */
export function IconCount({ icon: Icon, count, noun, className }: { icon: LucideIcon; count: number; noun: string; className?: string }) {
  const words = `${count.toLocaleString()} ${noun}${count === 1 ? "" : "s"}`;
  return (
    <span className={cn("inline-flex shrink-0 items-center gap-1 text-meta tabular-nums text-muted-foreground", className)} title={words}>
      <Icon aria-hidden className="size-3" />
      <span aria-hidden>{count.toLocaleString()}</span>
      <span className="sr-only">{words}</span>
    </span>
  );
}

// ── Hint (the sentence behind a heading) ────────────────────────────────────────────────────────────

/**
 * What a heading means, one press or hover away: a quiet ⓘ beside the title. The page shows the parts; the sentence
 * that explains them lives here, so it is still read by a screen reader and reachable by keyboard.
 */
export function Hint({ children, label = "About this", className }: { children: ReactNode; label?: string; className?: string }) {
  if (children === null || children === undefined || children === false || children === "") return null;
  return (
    <TooltipProvider delayDuration={200}>
      <Tooltip>
        <TooltipTrigger asChild>
          <button type="button" className={cn("af-hint", className)} aria-label={label}>
            <Info aria-hidden />
          </button>
        </TooltipTrigger>
        <TooltipContent side="bottom" align="start" className="max-w-sm text-pretty">
          {children}
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}
