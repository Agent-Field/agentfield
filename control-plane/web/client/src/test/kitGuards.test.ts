import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

/*
 * Guards for the integrated control-plane redesign: each shared answer lives in one place, and a screen that builds
 * its own copy fails here with the file named. See control-plane/web/client/docs/shared-kit.md for why each one won.
 */

const SRC = join(__dirname, "..");
const ROOT = join(SRC, "..");

function files(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return files(p);
    return /\.(ts|tsx)$/.test(name) && !/\.test\.tsx?$/.test(name) ? [p] : [];
  });
}

const ALL = files(SRC).map((p) => ({ path: relative(SRC, p), text: readFileSync(p, "utf8") }));

/** The redesigned screens and the kit: no local duration formatter here, ever. */
const REDESIGNED = ["components/kit/", "components/runDetail/", "components/authorization/", "pages/dashboard/", "pages/runLog/", "pages/agentNodes/"];

function offenders(pattern: RegExp, allowed: (path: string) => boolean): string[] {
  return ALL.filter((f) => !allowed(f.path) && pattern.test(f.text)).map((f) => f.path);
}

describe("shared kit guards", () => {
  it("only the node-health model asks whether a node is online", () => {
    expect(offenders(/\bisNodeOnline\(/, (p) => p === "utils/lifecycle-status.ts" || p === "utils/nodeHealth.ts")).toEqual([]);
  });

  it("one metric tile, one status chip: no Figure, HealthDot or CallBars anywhere", () => {
    expect(offenders(/\b(function|const) (Figure|HealthDot|CallBars|FleetDots)\b|<(Figure|HealthDot|CallBars|FleetDots)\b/, () => false)).toEqual([]);
  });

  it("only the kit defines the node face, status chip, sparkline, stat tile, icon count, data fields and error groups", () => {
    const kit: Record<string, string> = {
      NodeAvatar: "components/kit/NodeAvatar.tsx",
      NodeName: "components/kit/NodeAvatar.tsx",
      AnyAgentAvatar: "components/kit/NodeAvatar.tsx",
      StatusChip: "components/kit/StatusChip.tsx",
      Sparkline: "components/kit/Sparkline.tsx",
      StatTile: "components/kit/StatTile.tsx",
      StatTiles: "components/kit/StatTile.tsx",
      IconCount: "components/kit/Kit.tsx",
      DataFields: "components/kit/DataFields.tsx",
      UnitMeter: "components/kit/UnitMeter.tsx",
      Hint: "components/kit/Kit.tsx",
      ErrorGroups: "components/kit/ErrorGroups.tsx",
      ERROR_BARS: "components/kit/ErrorGroups.tsx",
      groupTrend: "components/kit/failureGroups.ts",
      runsLink: "components/kit/failureGroups.ts",
    };
    for (const [name, home] of Object.entries(kit)) {
      expect(offenders(new RegExp(`\\b(function|const) ${name}\\b`), (p) => p === home), name).toEqual([]);
    }
  });

  it("the line sparkline is gone: every trend draws with the kit bars", () => {
    expect(offenders(/components\/ui\/Sparkline|function Sparkline\b|normalizeForSparkline\(/, (p) => p === "components/kit/Sparkline.tsx")).toEqual([]);
  });

  it("figures draw with the kit tile: no ToneBadge, Stat strip or receipt waffle", () => {
    expect(offenders(/\b(function|const) (ToneBadge|StatRow|StatArrow|Stat|ReceiptWaffle)\b|<(ToneBadge|StatRow|StatArrow|Stat|ReceiptWaffle)\b/, () => false)).toEqual([]);
  });

  it("a node's hue comes only from kit/identity", () => {
    expect(offenders(/function hueFromName\b|HUE_RING\s*=/, (p) => p === "components/kit/identity.ts")).toEqual([]);
  });

  it("durations on the redesigned screens come from utils/duration", () => {
    const local = /function (formatDuration|formatSpan|formatMs)\b/;
    expect(offenders(local, (p) => !REDESIGNED.some((d) => p.startsWith(d)) && p !== "components/RunTrace.tsx" && p !== "pages/runsPageUtils.ts")).toEqual([]);
  });

  it("tailwind.config.js declares transitionDuration once", () => {
    const config = readFileSync(join(ROOT, "tailwind.config.js"), "utf8");
    expect(config.match(/^\s*transitionDuration\s*:/gm)?.length).toBe(1);
  });
});
