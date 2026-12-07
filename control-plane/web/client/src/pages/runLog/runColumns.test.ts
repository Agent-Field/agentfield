import { describe, expect, it } from "vitest";
import { DEFAULT_LAYOUT, gridTemplate, moveColumn, normalizeLayout, resizeColumn, toggleColumn, visibleColumns } from "./runColumns";

describe("run list columns", () => {
  it("restores a stored layout, adding columns it lacks and dropping unknown ones", () => {
    const l = normalizeLayout({ order: ["cause", "run", "bogus", "duration"], hidden: ["run", "input"], widths: { cause: 10, steps: 90 } });
    expect(l.order[0]).toBe("run");
    expect(new Set(l.order)).toEqual(new Set(DEFAULT_LAYOUT.order));
    expect(l.hidden).toEqual(["input"]);
    expect(l.widths.cause).toBe(120);
    expect(l.widths.steps).toBe(90);
    expect(normalizeLayout("junk")).toEqual(DEFAULT_LAYOUT);
  });

  it("hides, moves and resizes, keeping the run column first and shown", () => {
    let l = toggleColumn(DEFAULT_LAYOUT, "steps");
    expect(visibleColumns(l, false).map((c) => c.id)).not.toContain("steps");
    expect(toggleColumn(l, "run")).toBe(l);
    l = moveColumn(l, "cause", -1);
    expect(l.order.slice(0, 3)).toEqual(["run", "cause", "input"]);
    expect(moveColumn(l, "cause", -1)).toBe(l);
    l = resizeColumn(l, "input", 300);
    expect(gridTemplate(l, visibleColumns(l, false))).toContain("300px");
    expect(resizeColumn(l, "input", undefined).widths.input).toBeUndefined();
  });

  it("shows only the compact set with the preview open, cause taking the spare width", () => {
    const cols = visibleColumns(DEFAULT_LAYOUT, true).map((c) => c.id);
    expect(cols).toEqual(["run", "cause", "started", "duration"]);
    const t = gridTemplate(DEFAULT_LAYOUT, visibleColumns(DEFAULT_LAYOUT, true));
    expect(t.split(" ").filter((p) => p.includes("1fr"))).toHaveLength(1);
    const noCause = toggleColumn(DEFAULT_LAYOUT, "cause");
    expect(gridTemplate(noCause, visibleColumns(noCause, false))).toMatch(/^2\.25rem minmax\(/);
  });
});
