import type { CSSProperties } from "react";

/*
 * Agent-node identity, from the WorkAF avatar language (F10, theme/avatars.ts): a fixed ring of twelve hues, one
 * picked from the node's name. The same node gets the same hue on every screen (Dashboard, Runs, the waterfall,
 * Access, Agent nodes), so a colour always points at one node. Two nodes may share a hue, never a name; the name
 * is always said beside the tile.
 */

/** The ring, in OKLCH degrees; each has a --id-<hue>-fill and --id-<hue>-ink token in src/index.css. */
export const HUE_RING = [20, 40, 65, 95, 125, 150, 170, 200, 240, 265, 285, 330] as const;
export type RingHue = (typeof HUE_RING)[number];

/** The hue for a node id (WorkAF hueFromName: the same hash, so a node keeps its colour across products). */
export function hueFromName(name: string): RingHue {
  const s = name.trim().replace(/^@/, "").toLowerCase();
  let n = 0;
  for (let i = 0; i < s.length; i++) n = (n * 31 + s.charCodeAt(i)) >>> 0;
  return HUE_RING[n % HUE_RING.length];
}

/** The tile fill and mark ink of a node, as tokens. */
export function identityColors(name: string): { fill: string; ink: string; mark: string } {
  const h = hueFromName(name);
  const fill = `hsl(var(--id-${h}-fill))`;
  const ink = `hsl(var(--id-${h}-ink))`;
  // A chart mark between the two steps: strong enough on the card in both themes, still the node's own hue.
  return { fill, ink, mark: `color-mix(in oklab, ${fill} 35%, ${ink})` };
}

/** CSS variables a part reads as var(--id-fill), var(--id-ink) and var(--id-mark). */
export function identityStyle(name: string): CSSProperties {
  const c = identityColors(name);
  return { "--id-fill": c.fill, "--id-ink": c.ink, "--id-mark": c.mark } as CSSProperties;
}
