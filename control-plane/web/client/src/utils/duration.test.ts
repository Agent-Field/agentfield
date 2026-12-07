import { describe, expect, it } from "vitest";
import { formatDuration } from "./duration";

describe("formatDuration", () => {
  it("says a missing value as a dash", () => {
    expect(formatDuration(undefined)).toBe("—");
    expect(formatDuration(null)).toBe("—");
    expect(formatDuration(Number.NaN)).toBe("—");
  });
  it("rounds and picks the unit", () => {
    expect(formatDuration(74)).toBe("74ms");
    expect(formatDuration(265.6)).toBe("266ms");
    expect(formatDuration(1564)).toBe("1.6s");
    expect(formatDuration(25_400)).toBe("25s");
    expect(formatDuration(61_000)).toBe("1m 1s");
    expect(formatDuration(125_000)).toBe("2m 5s");
    expect(formatDuration(120_000)).toBe("2m");
    expect(formatDuration(3_780_000)).toBe("1h 3m");
    expect(formatDuration(3 * 3_600_000)).toBe("3h");
    expect(formatDuration(26 * 3_600_000)).toBe("1d 2h");
  });
  it("never shows 60 of a smaller unit", () => {
    expect(formatDuration(119_700)).toBe("2m");
    expect(formatDuration(3_599_999)).toBe("1h");
    expect(formatDuration(59_600)).toBe("1m");
    expect(formatDuration(9_960)).toBe("10s");
  });
});
