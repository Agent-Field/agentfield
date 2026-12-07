import { Globe } from "lucide-react";
import { cn } from "@/lib/utils";
import type { NodeHealthKey } from "@/utils/nodeHealth";
import { identityStyle } from "./identity";

/*
 * An agent node's face: the WorkAF agent tile (F10, theme/avatars.ts AGENT) in the node's own hue, carrying the node's
 * monogram, so two nodes that share a hue still look different ("AP" accounts-payable, "In" intake). The tile says
 * the node's state in its corner, the way WorkAF's status faces do, so state reads even where a row has no room for
 * words: nothing when ready, a red × when it can't be reached, a grey bar and a faded tile when its heartbeats
 * stopped, an amber dot when it waits on you. The name is always said beside it or in the hover.
 */

export type AvatarSize = "xs" | "sm" | "md" | "lg";
const PX: Record<AvatarSize, number> = { xs: 16, sm: 20, md: 24, lg: 32 };

type Face = "idle" | "failed" | "asleep" | "needs_you";

/** The face for a node-health state; anything not listed is idle (no badge). */
function faceFor(health?: NodeHealthKey): Face {
  switch (health) {
    case "unreachable":
    case "degraded":
      return "failed";
    case "offline":
    case "stopped":
      return "asleep";
    case "waiting":
      return "needs_you";
    default:
      return "idle";
  }
}

/** Words of a node id that say nothing about which node it is. */
const GENERIC = new Set(["service", "svc", "agent", "node", "server", "worker", "bot", "api"]);

/**
 * A node's monogram: the first letters of its first two telling words ("accounts-payable" → "AP",
 * "order-orchestrator" → "OO"), or the first two letters of a one-word name ("intake" → "In"). "-service" and
 * the like are skipped, so "fraud-service" is "Fr", not "FS".
 */
export function monogram(id: string): string {
  const words = id
    .trim()
    .replace(/^@/, "")
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
  const telling = words.filter((w) => !GENERIC.has(w.toLowerCase()));
  const use = telling.length ? telling : words;
  if (!use.length) return "?";
  if (use.length === 1) {
    const w = [...use[0]];
    return (w[0].toUpperCase() + (w[1] ?? "").toLowerCase()).trim();
  }
  return ([...use[0]][0] + [...use[1]][0]).toUpperCase();
}

export function NodeAvatar({
  id,
  size = "sm",
  health,
  title,
  className,
}: {
  /** The node id: it picks the hue and the monogram, so one node looks the same everywhere. */
  id: string;
  size?: AvatarSize;
  /** The node's state, drawn as the corner badge. Omit where the state isn't known (a node named in a rule). */
  health?: NodeHealthKey;
  title?: string;
  className?: string;
}) {
  const face = faceFor(health);
  const px = PX[size];
  // At 16px two letters blur; the smallest face keeps the first one.
  const mono = size === "xs" ? [...monogram(id)][0]!.toUpperCase() : monogram(id);
  return (
    <svg
      viewBox="0 0 32 32"
      width={px}
      height={px}
      className={cn("af-avatar", className)}
      data-face={face}
      style={identityStyle(id)}
      role={title ? "img" : undefined}
      aria-label={title}
      aria-hidden={title ? undefined : true}
    >
      {title ? <title>{title}</title> : null}
      <rect className="af-avatar-tile" x="1" y="1" width="30" height="30" rx="11" />
      <text className="af-avatar-mono" x="16" y="16.6" textAnchor="middle" dominantBaseline="central" data-len={mono.length}>
        {mono}
      </text>
      {face === "needs_you" ? (
        <circle className="af-avatar-badge af-avatar-amber" cx="26.5" cy="26.5" r="5.5" />
      ) : face === "failed" ? (
        <>
          <circle className="af-avatar-badge af-avatar-fail" cx="26.5" cy="26.5" r="5.5" />
          <path className="af-avatar-x" d="M24.4 24.4 L28.6 28.6 M28.6 24.4 L24.4 28.6" strokeWidth="1.8" />
        </>
      ) : face === "asleep" ? (
        <>
          <circle className="af-avatar-badge af-avatar-off" cx="26.5" cy="26.5" r="5.5" />
          <path className="af-avatar-dash" d="M24 26.5 H29" strokeWidth="1.8" />
        </>
      ) : null}
    </svg>
  );
}

/** A node named inline: its face and its id, one unit that never wraps apart. `to` is left to the caller's link. */
export function NodeName({
  id,
  size = "xs",
  health,
  className,
  muted,
}: {
  id: string;
  size?: AvatarSize;
  health?: NodeHealthKey;
  className?: string;
  /** The id in the quiet ink (a second clause in a row). */
  muted?: boolean;
}) {
  return (
    <span className={cn("inline-flex min-w-0 items-center gap-1.5 align-middle", className)} translate="no">
      <NodeAvatar id={id} size={size} health={health} />
      <span className={cn("truncate", muted && "text-muted-foreground")}>{id}</span>
    </span>
  );
}

/** A rule that names every agent: the avatar tile in the field grey with a globe, so it lines up with real faces. */
export function AnyAgentAvatar({ size = "sm", className }: { size?: AvatarSize; className?: string }) {
  const px = PX[size];
  return (
    <span className={cn("af-avatar-any", className)} style={{ width: px, height: px }} aria-hidden>
      <Globe strokeWidth={2} />
    </span>
  );
}
