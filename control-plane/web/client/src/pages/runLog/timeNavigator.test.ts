import { describe, expect, it } from "vitest";
import { DEFAULT_QUERY } from "./runLogQuery";
import {
  barsForWidth,
  clampDomain,
  liveEdge,
  MIN_SPAN,
  overviewFor,
  panBy,
  previewTransform,
  previousPeriod,
  queryForDomain,
  snapToLive,
  zoomAt,
} from "./timeNavigator";

const H = 3_600_000;
const T = Date.parse("2026-12-04T12:00:00Z");
const edge = T;

describe("zoom", () => {
  it("keeps the instant under the pointer still", () => {
    const d = { from: T - 4 * H, to: T - 2 * H };
    const z = zoomAt(d, 0.5, 0.25, edge);
    const before = d.from + 0.25 * (d.to - d.from);
    const after = z.from + 0.25 * (z.to - z.from);
    expect(after).toBe(before);
    expect(z.to - z.from).toBe(H);
  });

  it("never zooms narrower than five minutes", () => {
    const z = zoomAt({ from: T - 10 * 60_000, to: T }, 0.01, 0.5, edge);
    expect(z.to - z.from).toBe(MIN_SPAN);
  });

  it("zooming out at the live edge stays at the live edge", () => {
    const z = zoomAt({ from: T - H, to: T }, 2, 1, edge);
    expect(z).toEqual({ from: T - 2 * H, to: T });
  });
});

describe("pan", () => {
  it("stops at the live edge and keeps the span", () => {
    const p = panBy({ from: T - 2 * H, to: T - H }, 3 * H, edge);
    expect(p).toEqual({ from: T - H, to: T });
  });

  it("moves back in time freely", () => {
    expect(panBy({ from: T - H, to: T }, -H, edge)).toEqual({ from: T - 2 * H, to: T - H });
  });
});

describe("live edge", () => {
  it("snaps a window that ends near now onto now", () => {
    expect(snapToLive({ from: T - H - 30_000, to: T - 30_000 }, edge, 60_000)).toEqual({ from: T - H, to: T });
    expect(snapToLive({ from: T - 2 * H, to: T - H }, edge, 60_000)).toEqual({ from: T - 2 * H, to: T - H });
  });

  it("ends on the next whole minute", () => {
    expect(liveEdge(T + 1)).toBe(T + 60_000);
  });

  it("turns a live window with a preset's span back into the preset", () => {
    expect(queryForDomain(DEFAULT_QUERY, { from: T - H, to: T }, edge).range).toBe("1h");
    const past = queryForDomain(DEFAULT_QUERY, { from: T - 3 * H, to: T - 2 * H }, edge);
    expect(past.range).toBe("custom");
    expect(past.from).toBe(new Date(T - 3 * H).toISOString());
  });

  it("clamps a window past now back to now", () => {
    expect(clampDomain({ from: T, to: T + H }, edge)).toEqual({ from: T - H, to: T });
  });
});

describe("overview", () => {
  it("shows at least six windows of context", () => {
    const o = overviewFor({ from: T - H, to: T }, edge);
    expect(o.to - o.from).toBeGreaterThanOrEqual(6 * H);
    expect(o.to).toBe(edge);
  });

  it("holds still while the window stays inside it", () => {
    const o = overviewFor({ from: T - H, to: T }, edge);
    expect(overviewFor({ from: T - 3 * H, to: T - 2 * H }, edge, o)).toBe(o);
  });

  it("moves when the window leaves it", () => {
    const o = overviewFor({ from: T - H, to: T }, edge);
    const far = overviewFor({ from: T - 50 * H, to: T - 49 * H }, edge, o);
    expect(far).not.toBe(o);
    expect(far.from).toBeLessThanOrEqual(T - 50 * H);
  });
});

describe("drawing", () => {
  it("previews a pan as a pure shift", () => {
    expect(previewTransform({ from: 0, to: 100 }, { from: 50, to: 150 }, 200)).toBe("translate3d(-100.00px,0,0) scaleX(1.00000)");
  });

  it("previews a zoom-in about the left edge", () => {
    expect(previewTransform({ from: 0, to: 100 }, { from: 0, to: 50 }, 200)).toBe("translate3d(0.00px,0,0) scaleX(2.00000)");
  });

  it("asks for about one bar per eight pixels", () => {
    expect(barsForWidth(1200)).toBe(150);
    expect(barsForWidth(40)).toBe(12);
  });

  it("compares against the period just before", () => {
    expect(previousPeriod({ from: 100, to: 160 })).toEqual({ from: 40, to: 100 });
  });
});
