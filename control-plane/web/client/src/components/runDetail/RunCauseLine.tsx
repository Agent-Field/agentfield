import { useLayoutEffect, useRef, useState } from "react";
import { useStepDetail } from "@/hooks/queries";
import { StatusMark } from "@/components/kit/StatusMark";
import { cn } from "@/lib/utils";
import { formatOffset, type RunCauseInfo } from "./traceModel";
import { formatDuration } from "@/utils/duration";

/** The run's error block, so the call panel can point back to it instead of repeating the error. */
export const RUN_ERROR_ID = "run-error";

/** Whether the block shows the call's own error text (not the "nothing ran for …" note of an idle timeout). */
export function causeShowsError(cause: RunCauseInfo): boolean {
  return cause.idleMs == null;
}

/** Bring the run's error block into view and focus it. */
export function showRunError() {
  const el = document.getElementById(RUN_ERROR_ID);
  if (!el) return;
  el.scrollIntoView({ block: "nearest", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  el.focus({ preventScroll: true });
}

/**
 * The cause, first under the run's title: where the run went wrong (one line, the call's name jumps to it) and
 * why (the error itself, mono, up to three lines, "More" for the rest). One block per run however many calls
 * failed: the first failing call leads and the count says how many more.
 */
export function RunCauseLine({ cause, onJump }: { cause: RunCauseInfo; onJump: (id: string) => void }) {
  const { node } = cause;
  // The lightweight run graph has no error text; the call's own record does (and the detail pane reads the same
  // cached record, since the cause is selected first).
  const { data } = useStepDetail(node.id);
  const reason = data?.error_message?.trim() || node.step.status_reason?.trim() || "";
  const timedOut = node.status === "timeout";
  const ink = timedOut ? "text-status-warning" : "text-status-error";

  const lead =
    cause.failing > 1 ? (
      <>
        <span className="af-figure">
          {cause.failing} of {cause.total}
        </span>{" "}
        calls {timedOut ? "failed or timed out" : "failed"}. First in
      </>
    ) : timedOut ? (
      <>Timed out in</>
    ) : (
      <>Failed in</>
    );

  const why =
    cause.idleMs != null && cause.lastChildEndOffsetMs != null
      ? `nothing ran for ${formatOffset(cause.idleMs)} after its last call finished at +${formatOffset(cause.lastChildEndOffsetMs)}`
      : reason;

  const [open, setOpen] = useState(false);
  const [clamped, setClamped] = useState(false);
  const textRef = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => {
    const el = textRef.current;
    if (el && !open) setClamped(el.scrollHeight > el.clientHeight + 1);
  }, [why, open]);

  return (
    <section
      id={RUN_ERROR_ID}
      tabIndex={-1}
      aria-label={timedOut ? "Why it timed out" : "Why it failed"}
      className={cn("flex min-w-0 flex-col gap-1 rounded-panel px-3 py-2 outline-none", timedOut ? "bg-status-warning/[0.08]" : "bg-status-error/[0.07]")}
    >
      <p className="m-0 flex min-w-0 items-center gap-1.5 text-body">
        <StatusMark status={node.status} className="shrink-0" />
        <span className={cn("shrink-0 font-medium", ink)}>{lead}</span>
        <button
          type="button"
          onClick={() => {
            onJump(node.id);
            // Land in the call tree on the cause, so the arrow keys carry on from there.
            requestAnimationFrame(() => document.getElementById("run-call-tree")?.focus({ preventScroll: true }));
          }}
          className="shrink-0 rounded-sm font-medium text-foreground underline decoration-rule decoration-1 underline-offset-[3px] hover:decoration-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          aria-keyshortcuts="E"
        >
          {node.step.reasoner_id}
        </button>
        <span className="min-w-0 truncate text-muted-foreground">on {node.step.agent_node_id}</span>
        {cause.failing <= 1 && cause.node.parent === null ? (
          <span className="af-figure shrink-0 text-muted-foreground">after {formatDuration(node.endMs - node.startMs)}</span>
        ) : null}
      </p>
      {why ? (
        <>
          <p ref={textRef} className={cn("m-0 whitespace-pre-wrap break-words font-mono text-meta text-foreground", !open && "line-clamp-3")}>
            {why}
          </p>
          {clamped || open ? (
            <button
              type="button"
              aria-expanded={open}
              onClick={() => setOpen((o) => !o)}
              className="self-start rounded-sm text-meta text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              {open ? "Less" : "More"}
            </button>
          ) : null}
        </>
      ) : null}
    </section>
  );
}
